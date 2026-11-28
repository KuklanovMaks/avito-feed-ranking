"""Explicit training-only objective override; validation keeps its original CE."""

from contextlib import contextmanager

import numpy as np
import torch

from avito_ranker import trainer as trainer_module
from avito_ranker.objectives import feed_losses as ordinary_ce


def train_scale(dataset, sha):
    """Read only the pinned train counts/offsets, including every eligible feed."""
    counts, lengths, files = [], [], {}
    for directory in dataset.paths:
        p = np.fromfile(directory / "positives.bin", dtype=np.int32)
        offsets = np.fromfile(directory / "candidate_offsets.bin", dtype=np.int64)
        m = np.diff(offsets)
        if len(p) != len(m) or (m <= 0).any() or ((p < 0) | (p > m)).any():
            raise ValueError("Invalid train positive counts or candidate offsets.")
        counts.append(p)
        lengths.append(m)
        for name in ("positives.bin", "candidate_offsets.bin", "manifest.json"):
            files[str(directory / name)] = sha(directory / name)
    p, m = np.concatenate(counts), np.concatenate(lengths)
    indices = np.flatnonzero((p > 0) & (p < m))
    if not np.array_equal(indices, dataset.eligible):
        raise ValueError("Scale population differs from the training sampler.")
    p = p[indices]
    if not len(p):
        raise ValueError("No informative training feeds.")
    z = np.cumsum(1 / np.log2(np.arange(1, int(p.max()) + 1) + 1))
    weights = p / z[p - 1]
    return {
        "scale": float(1 / weights.mean()),
        "mean_weight": float(weights.mean()),
        "eligible": len(p),
        "files": files,
        "max_weight": float(weights.max()),
    }


def idcg_ce(scores, target, mask, scale):
    ce = ordinary_ce(scores, target, mask)
    p = ((target == 1) & mask).sum(1)
    eligible = (p > 0) & (p < mask.sum(1))
    discount = 1 / torch.log2(
        torch.arange(scores.shape[1], device=scores.device).float() + 2
    )
    z = discount.cumsum(0)[p[eligible] - 1]
    return ce * (float(scale) * p[eligible].float() / z)


@contextmanager
def training_objective(arm, scale):
    """Patch only the trainer's imported binding, and always restore it."""
    if arm not in ("ce", "idcg_ce") or trainer_module.feed_losses is not ordinary_ce:
        raise ValueError("Unknown arm or another objective override is active.")
    replacement = (
        ordinary_ce if arm == "ce" else lambda s, y, m: idcg_ce(s, y, m, scale)
    )
    trainer_module.feed_losses = replacement
    try:
        yield
    finally:
        trainer_module.feed_losses = ordinary_ce


class GroupCheckedLoader:
    """Check complete logical groups without changing feed order or packing."""

    def __init__(self, loader):
        self.loader = loader

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        sampler = self.batch_sampler
        group, consumed = sampler.start_group, 0
        for batch in self.loader:
            expected = min(
                sampler.logical_batch,
                len(sampler.indices) - group * sampler.logical_batch,
            )
            if (
                batch["group"] != group
                or batch["group_size"] != expected
                or expected <= 0
            ):
                raise ValueError("Changed logical group number or denominator.")
            mask, target = batch["candidate_mask"], batch["target"]
            p = ((target == 1) & mask).sum(1)
            if not ((p > 0) & (p < mask.sum(1))).all():
                raise ValueError("Training group contains an uninformative feed.")
            consumed += len(p)
            if consumed > expected or bool(batch["group_end"]) != (
                consumed == expected
            ):
                raise ValueError(
                    "Incomplete, duplicated or mislabelled microbatch group."
                )
            if batch["group_end"]:
                group, consumed = group + 1, 0
            yield batch
        if consumed:
            raise ValueError("Loader ended inside an optimizer group.")


class NamedLossLogger:
    def __init__(self, logger, arm):
        self.logger, self.arm = logger, arm

    def __getattr__(self, name):
        return getattr(self.logger, name)

    def scalars(self, values, step):
        values = dict(values)
        if "train/loss" in values:
            values[f"train/{self.arm}"] = values.pop("train/loss")
        self.logger.scalars(values, step)
