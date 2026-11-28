"""Fixed seen-train diagnostics, explicitly separate from full validation quality."""

import hashlib
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from common import atomic_json
from position_data import PositionDataset, collate_positions
from position_runtime import offsets_for
from torch.utils.data import DataLoader

from avito_ranker.checkpoint import restore_rng, rng_state
from avito_ranker.data import FeedIndex
from avito_ranker.features import prepare_batch
from avito_ranker.objectives import feed_losses

AUDIT_INDICES_SHA = "92250593f764ed47cb26c6add00bc2a566abaac719bea6aa764482cec461fa5d"


def check_audit_sample(indices):
    digest = hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
    if len(indices) != 512 or digest != AUDIT_INDICES_SHA:
        raise ValueError(
            "Fixed diagnostic indices differ from the root-verified512-feed sample."
        )
    return digest


class AuditSampler:
    def __init__(self, indices):
        self.indices = indices

    def __iter__(self):
        for start in range(0, len(self.indices), 16):
            yield [FeedIndex(int(i)) for i in self.indices[start : start + 16]]


def audit_indices(dataset):
    return np.sort(
        np.random.default_rng(42).choice(dataset.eligible, 512, replace=False)
    )


@torch.no_grad()
def train_audit(
    trainer, dataset, store, sidecar, directory, indices, parent_scores=None
):
    index_sha = check_audit_sample(indices)
    loader = DataLoader(
        PositionDataset(dataset, sidecar),
        batch_sampler=AuditSampler(indices),
        collate_fn=collate_positions,
        num_workers=0,
        generator=torch.Generator().manual_seed(42),
    )
    state, was_training = rng_state(), trainer.model.training
    old_diagnostics = trainer.model.collect_diagnostics
    rows = {
        name: []
        for name in (
            "feed_id",
            "item_id",
            "score",
            "offset",
            "target",
            "bucket",
            "timestamp",
            "length",
        )
    }
    losses = {name: [] for name in ("relevance_ce", "composite_ce", "offset_only_ce")}
    first_batch = None
    try:
        trainer.model.eval()
        trainer.model.diagnostics(False)
        for batch in loader:
            b = prepare_batch(batch, store)
            if first_batch is None:
                first_batch = b
            with trainer._autocast():
                score = trainer.model(b)
            mask = b["candidate_mask"]
            bias = getattr(trainer.model, "position_bias", score.new_zeros(3))
            offset = offsets_for(b["observed_pos"], bias, mask)
            for name, value in (
                ("relevance_ce", score),
                ("composite_ce", score + offset),
                ("offset_only_ce", offset),
            ):
                losses[name].append(feed_losses(value, b["target"], mask).cpu().numpy())
            for name, value in (
                ("score", score),
                ("offset", offset),
                ("item_id", b["item_id"]),
                ("target", b["target"]),
                (
                    "bucket",
                    (b["observed_pos"] >= 5).long()
                    + (b["observed_pos"] >= 20).long()
                    + (b["observed_pos"] >= 50).long(),
                ),
            ):
                rows[name].append(value[mask].cpu().numpy())
            for name, value in (
                ("feed_id", b["feed_id"]),
                ("timestamp", b["timestamp"]),
                ("length", mask.sum(1)),
            ):
                rows[name].append(value.cpu().numpy())
        arrays = {name: np.concatenate(parts) for name, parts in rows.items()}
        offsets = np.r_[0, np.cumsum(arrays["length"])]
        centered_score, centered_bias = arrays["score"].copy(), arrays["offset"].copy()
        for left, right in pairwise(offsets):
            centered_score[left:right] -= centered_score[left:right].mean()
            centered_bias[left:right] -= centered_bias[left:right].mean()
        result = {
            "scope": "Fixed512 seen-train informative feeds, eval mode; not an independent validation estimate.",
            "indices_sha256": index_sha,
            "feeds": len(indices),
            **{
                name: float(np.concatenate(parts).mean(dtype=np.float64))
                for name, parts in losses.items()
            },
            "candidate_weighted_centered_relevance_rms": float(
                np.sqrt(np.mean(centered_score.astype(float) ** 2))
            ),
            "candidate_weighted_centered_offset_rms": float(
                np.sqrt(np.mean(centered_bias.astype(float) ** 2))
            ),
        }
        if parent_scores is not None:
            with np.load(parent_scores, allow_pickle=False) as parent:
                if any(
                    not np.array_equal(arrays[key], parent[key])
                    for key in (
                        "feed_id",
                        "length",
                        "item_id",
                        "target",
                        "bucket",
                        "timestamp",
                    )
                ):
                    raise ValueError("The fixed train diagnostic sample changed.")
                delta = arrays["score"] - parent["score"]
            for left, right in pairwise(offsets):
                delta[left:right] -= delta[left:right].mean()
            denominator = float(np.linalg.norm(delta) * np.linalg.norm(centered_bias))
            result["centered_delta_relevance_vs_offset_cosine"] = (
                float(np.dot(delta, centered_bias) / denominator)
                if denominator
                else None
            )
            result["interpretation"] = (
                "Compensation is descriptive and does not identify causal presentation effects. Full relevance-only validation decides transfer."
            )
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(directory / "scores.npz", **arrays)
        atomic_json(directory / "summary.json", result)
        return result, first_batch
    finally:
        trainer.model.train(was_training)
        trainer.model.diagnostics(old_diagnostics)
        restore_rng(state)
