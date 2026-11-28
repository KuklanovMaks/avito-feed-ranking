"""Fixed vector geometry is computed in FP32 outside the learned graph."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm.auto import tqdm

from .engineered import FEATURE_SCHEMA, prepare_engineered
from .preprocessing import fingerprint, source_manifest
from .target_prior import prepare_target_prior


class EmbeddingStore:
    """Frozen int8 banks, one bank per dataset split; never part of a checkpoint."""

    def __init__(
        self,
        split_dirs,
        device="cuda",
        on_gpu=True,
        exposure_index=None,
        target_prior_index=None,
        target_prior_split=None,
    ):
        if target_prior_index is not None:
            if (
                on_gpu
                or exposure_index is not None
                or target_prior_split not in ("train", "val")
            ):
                raise ValueError(
                    "Target priors require CPU banks, a train/val mode and no legacy exposure index."
                )
        elif target_prior_split is not None:
            raise ValueError("Target-prior split provided without its verified index.")
        self.target_prior_index = target_prior_index
        self.target_prior_split = target_prior_split
        self.exposure_index = exposure_index
        self.device = torch.device(device)
        self.on_gpu = on_gpu and self.device.type == "cuda"
        self.banks = []
        self.signatures = []
        for split_dir in split_dirs:
            self.signatures.append(fingerprint(source_manifest(Path(split_dir))))
            path = Path(split_dir) / "item_embeddings"
            meta = json.loads((path / "data.meta").read_text())
            if (
                meta["dtype"] != "int8"
                or meta["shape"][1] != 128
                or meta["order"] != "C"
            ):
                raise ValueError(f"Unexpected embedding format in {path}")
            bank = np.memmap(
                path / "data.memmap",
                dtype=np.int8,
                mode="r",
                shape=tuple(meta["shape"]),
            )
            if self.on_gpu:
                cached = torch.empty(bank.shape, dtype=torch.int8, device=self.device)
                starts = range(0, len(bank), 1_000_000)
                for start in tqdm(
                    starts,
                    desc=f"Cache {Path(split_dir).name} embeddings",
                    unit="chunk",
                ):
                    cached[start : start + 1_000_000].copy_(
                        torch.from_numpy(bank[start : start + 1_000_000].copy())
                    )
                bank = cached
            self.banks.append(bank)

    def validate_dataset(self, dataset):
        expected = [manifest["fingerprint"] for manifest in dataset.manifests]
        if self.signatures != expected:
            raise ValueError(
                "Embedding banks and cached splits differ or have a different order."
            )

    def gather(self, indices, splits):
        result = torch.zeros(
            (*indices.shape, 128), device=self.device, dtype=torch.int8
        )
        for split, bank in enumerate(self.banks):
            selected = (splits[:, None] == split) & (indices >= 0)
            addresses = indices[selected].long()
            if not addresses.numel():
                continue
            if self.on_gpu:
                vectors = bank[addresses]
            else:
                vectors = torch.from_numpy(
                    np.asarray(bank[addresses.cpu().numpy()]).copy()
                )
                if self.device.type == "cuda":
                    vectors = vectors.pin_memory()
                vectors = vectors.to(self.device, non_blocking=True)
            result[selected] = vectors
        return result.float()


def _unit(vectors, present):
    norms = torch.linalg.vector_norm(vectors, dim=-1)
    valid = present & (norms > 0)
    unit = vectors / norms.clamp_min(1e-12).unsqueeze(-1)
    return unit.masked_fill(~valid.unsqueeze(-1), 0), valid


def bounded_log_norm(vectors, valid):
    """Fixed int8/128 upper bound; unavailable or zero vectors retain zero norm."""
    with torch.autocast(device_type=vectors.device.type, enabled=False):
        norm = torch.linalg.vector_norm(vectors.float(), dim=-1)
        return (norm.log1p() / math.log1p(128 * math.sqrt(128))).masked_fill(~valid, 0)


@torch.no_grad()
def prepare_batch(batch, store):
    """Preserve the 19 + 11 inputs and append fixed engineered side features."""
    with torch.autocast(device_type=store.device.type, enabled=False):
        return _prepare_batch(batch, store)


def _prepare_batch(batch, store):
    target_prior = prepare_target_prior(
        batch, store.target_prior_index, store.target_prior_split
    )
    exposure = (
        store.exposure_index.query(
            batch["item_id"], batch["timestamp"], batch["candidate_mask"]
        )
        if store.exposure_index is not None
        else np.zeros((*batch["item_id"].shape, 3), np.float32)
    )
    b = {
        key: value.to(store.device, non_blocking=True)
        if torch.is_tensor(value)
        else value
        for key, value in batch.items()
    }
    candidate_raw = store.gather(b["candidate_index"], b["split"])
    history_raw = store.gather(b["history_index"], b["split"])
    user_raw = b["user_vector"].float()
    candidate, cv = _unit(
        candidate_raw, b["candidate_mask"] & (b["candidate_index"] >= 0)
    )
    history, hv = _unit(history_raw, b["history_mask"] & (b["history_index"] >= 0))
    user, uv = _unit(
        user_raw, torch.ones(len(user_raw), device=store.device, dtype=torch.bool)
    )
    pair = cv & uv[:, None]
    cosine = (candidate * user[:, None]).sum(-1).masked_fill(~pair, 0)
    dot = (candidate_raw * user_raw[:, None]).sum(-1)
    logdot = (dot.sign() * dot.abs().log1p()).masked_fill(~pair, 0)
    recent_mask = hv[:, :10]
    recent_count = recent_mask.sum(1)
    similarities = torch.bmm(candidate, history[:, :10].transpose(1, 2))
    recent = similarities.masked_fill(~recent_mask[:, None], -torch.inf).amax(-1)
    recent_valid = cv & (recent_count[:, None] > 0)
    recent = recent.masked_fill(~recent_valid, 0)
    static, flags, feed = b["candidate_static"], b["candidate_flags"], b["feed_static"]
    continuous = torch.cat(
        [
            static[..., :10],
            cosine[..., None],
            logdot[..., None],
            recent[..., None],
            static[..., 10:],
        ],
        dim=-1,
    )
    candidate_numeric = torch.cat(
        [
            continuous,
            flags[..., :1].float(),
            cv[..., None].float(),
            flags[..., 1:].float(),
        ],
        dim=-1,
    )
    shared = torch.stack(
        [
            feed[:, 0].log1p(),
            feed[:, 1].log1p(),
            feed[:, 2].log1p(),
            hv.sum(1).float().log1p(),
            feed[:, 3].log1p(),
            recent_count.float().log1p(),
            feed[:, 4],
            uv.float(),
            feed[:, 5],
            feed[:, 6],
            feed[:, 7],
        ],
        dim=-1,
    )
    candidate_available = b["candidate_mask"][..., None].expand_as(continuous).clone()
    candidate_available[..., 10:12] &= pair[..., None]
    candidate_available[..., 12] &= recent_valid
    candidate_available[..., 13] &= b["candidate_category"] > 0
    candidate_available[..., 14] &= (b["candidate_category"] > 0) & (
        feed[:, None, 2] > 0
    )
    candidate_available[..., 15] &= flags[..., 0].bool()
    shared_available = torch.ones_like(shared[:, :7], dtype=torch.bool)
    shared_available[:, 6] = feed[:, 3] > 0
    evidence = torch.stack(
        [
            cosine,
            logdot,
            recent,
            pair.float(),
            recent_valid.float(),
            recent_count[:, None].expand_as(cosine).float().log1p(),
        ],
        dim=-1,
    )
    b.update(
        target_prior=target_prior.to(store.device, non_blocking=True),
        target_prior_index_sha256=(
            store.target_prior_index.manifest_sha256 if store.target_prior_index else ""
        ),
        candidate_exposure=torch.as_tensor(exposure, device=store.device),
        exposure_index_sha256=(
            store.exposure_index.manifest_sha256 if store.exposure_index else ""
        ),
        candidate_log_norm=bounded_log_norm(candidate_raw, cv),
        history_log_norm=bounded_log_norm(history_raw, hv),
        user_log_norm=bounded_log_norm(user_raw, uv),
        candidate_vector=candidate,
        history_vector=history,
        user_vector=user,
        candidate_valid=cv,
        history_valid=hv,
        user_valid=uv,
        pair_valid=pair,
        candidate_numeric=candidate_numeric,
        shared_numeric=shared,
        candidate_available=candidate_available,
        shared_available=shared_available,
        evidence=evidence,
    )
    b["engineered_features"] = prepare_engineered(b)
    b["engineered_feature_schema"] = FEATURE_SCHEMA
    return b
