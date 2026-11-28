"""Existing trainer, with fixed-endpoint artifacts and graceful group-boundary stops."""

import json
import os
import signal
import time

import numpy as np
import torch
from common import (
    TRAIN_MODES,
    atomic_json,
    fresh_model,
    mirror_file,
    persist,
    require_preflight,
    sha,
)

from avito_ranker.checkpoint import read_checkpoint, seed_everything
from avito_ranker.data import feed_progress
from avito_ranker.features import prepare_batch
from avito_ranker.objectives import feed_losses, ndcg_at_cutoffs
from avito_ranker.trainer import Trainer


class StopRequested(Exception):
    """The last completed optimizer group has been saved."""


class BoundaryLoader:
    def __init__(self, loader, trainer, deadline):
        self.loader, self.trainer, self.deadline = loader, trainer, deadline
        self.requested = False

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def request_stop(self, *_):
        self.requested = True

    def __iter__(self):
        boundary = True
        for batch in self.loader:
            if boundary and (self.requested or time.monotonic() >= self.deadline):
                self.trainer._save("last.pt")
                raise StopRequested()
            boundary = batch["group_end"]
            yield batch


class SignalTrainer(Trainer):
    def __init__(self, *args, campaign_sha, **kwargs):
        super().__init__(*args, **kwargs)
        self.campaign_sha = campaign_sha

    def _metadata(self):
        return {**super()._metadata(), "signal_campaign_sha256": self.campaign_sha}

    def _save(self, name):
        super()._save(name)
        if self.mirror_dir and sha(self.run_dir / name) != sha(self.mirror_dir / name):
            raise OSError(f"Drive checkpoint failed checksum verification: {name}")

    @torch.no_grad()
    def evaluate(self, loader, store, progress_position=0):
        """Export every feed from the same validation pass used by the trainer."""
        store.validate_dataset(loader.dataset)
        self.model.eval()
        self.model.diagnostics(False)
        rows, losses_sum, losses_count = [], 0.0, 0
        for batch in feed_progress(
            loader, "Validation", position=progress_position, leave=False
        ):
            b = prepare_batch(batch, store)
            with self._autocast():
                scores = self.model(b)
            if not torch.isfinite(scores[b["candidate_mask"]]).all():
                raise FloatingPointError("Nonfinite validation scores.")
            ndcg = ndcg_at_cutoffs(scores, b["target"], b["candidate_mask"])
            losses = feed_losses(scores, b["target"], b["candidate_mask"])
            losses_sum += losses.double().sum().item()
            losses_count += len(losses)
            values = {
                "feed_id": b["feed_id"],
                "user_id": b["user_id"],
                "timestamp": b["timestamp"],
                "history_length": b["history_mask"].sum(1),
                "candidate_count": b["candidate_mask"].sum(1),
                "positive_count": ((b["target"] > 0) & b["candidate_mask"]).sum(1),
                "missing_user": ~b["user_valid"],
                "ndcg_original": ndcg[None],
                "ndcg_at_10": ndcg[10],
                "ndcg_at_30": ndcg[30],
            }
            rows.append({key: value.cpu().numpy() for key, value in values.items()})
        arrays = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
        expected = np.concatenate(
            [
                np.fromfile(path / "feed_id.bin", dtype=np.int32)
                for path in loader.dataset.paths
            ]
        )
        if not np.array_equal(np.sort(arrays["feed_id"]), np.sort(expected)):
            raise ValueError("Validation export lost, duplicated or changed feeds.")
        if len(np.unique(arrays["feed_id"])) != len(expected):
            raise ValueError("Validation feed IDs are not unique.")
        metrics = {
            "validation/ndcg": float(arrays["ndcg_original"].mean(dtype=np.float64)),
            "validation/ndcg_at_10": float(arrays["ndcg_at_10"].mean(dtype=np.float64)),
            "validation/ndcg_at_30": float(arrays["ndcg_at_30"].mean(dtype=np.float64)),
            "validation/loss": losses_sum / losses_count,
        }
        h = arrays["history_length"]
        segments = {
            "history_empty": h == 0,
            "history_1_64": (h > 0) & (h <= 64),
            "history_65_256": h > 64,
            "missing_user_vector": arrays["missing_user"],
        }
        for name, mask in segments.items():
            if mask.any():
                metrics[f"validation_segments/{name}/ndcg"] = float(
                    arrays["ndcg_original"][mask].mean()
                )
                metrics[f"validation_segments/{name}/feeds"] = int(mask.sum())
        stem = f"validation_step_{self.step:06d}"
        path = self.run_dir / f"{stem}.npz"
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
        report = {
            "step": self.step,
            "seen_feeds": self.seen_feeds,
            "epoch": self.epoch,
            "next_group": self.next_group,
            "metrics": metrics,
            "feeds": len(expected),
            "per_feed_sha256": sha(path),
            "signal_campaign_sha256": self.campaign_sha,
            "endpoint_kind": "full_epoch" if self.next_group == 0 else "intermediate",
        }
        atomic_json(self.run_dir / f"{stem}.json", report)
        if self.mirror_dir:
            for artifact in (path, path.with_suffix(".json")):
                mirror_file(artifact, self.run_dir, self.mirror_dir)
        return metrics


def run_training(ctx, mode, resume=False, epochs=None, wall_minutes=360):
    if mode not in TRAIN_MODES:
        raise ValueError(
            "Control is preflight-only; reuse the verified compact endpoint."
        )
    gate = require_preflight(ctx)
    run, mirror = ctx.run / mode, ctx.mirror / mode
    checkpoint = run / "last.pt"
    config, extend = ctx.config, None
    if not resume and any(
        (directory / name).exists()
        for directory in (run, mirror)
        for name in ("last.pt", "metrics.jsonl", "status.json", "campaign.json")
    ):
        raise FileExistsError(
            "This arm already has local or persistent artifacts; use resume."
        )
    if resume:
        persistent = mirror / "last.pt"
        if (
            checkpoint.exists()
            and persistent.exists()
            and sha(checkpoint) != sha(persistent)
        ):
            raise ValueError(
                "Local and persistent last.pt disagree; select the intended checkpoint explicitly."
            )
        if not checkpoint.exists() and (mirror / "last.pt").exists():
            # Restore history before last.pt: a failed copy remains safely retryable.
            artifacts = [
                mirror / name
                for name in (
                    "metrics.jsonl",
                    "recipe.json",
                    "selection.json",
                    "campaign.json",
                    "status.json",
                )
            ]
            artifacts.extend(mirror.glob("validation_step_*.json"))
            artifacts.extend(mirror.glob("validation_step_*.npz"))
            artifacts.extend((mirror / "tensorboard").rglob("*"))
            for artifact in artifacts:
                if artifact.is_file():
                    mirror_file(artifact, ctx.mirror, ctx.run)
            mirror_file(mirror / "last.pt", ctx.mirror, ctx.run)
        saved = read_checkpoint(checkpoint)
        metadata = saved["metadata"]
        if metadata.get("signal_campaign_sha256") != ctx.identity_sha:
            raise ValueError("Resume checkpoint belongs to another signal campaign.")
        config = type(config)(**metadata["training"])
        if epochs is not None:
            if epochs <= config.epochs or epochs > 3:
                raise ValueError(
                    "An explicit extension must increase duration, up to 3 epochs."
                )
            extend = epochs
        del saved
    elif epochs is not None:
        raise ValueError(
            "Fresh arms always stop at one epoch; extensions require resume."
        )
    model, audit = fresh_model(ctx, mode)
    if audit != gate["modes"][mode]["initialization"]:
        raise ValueError("Fresh initialization differs from the CUDA preflight.")
    trainer = SignalTrainer(
        model,
        ctx.knots,
        run,
        config=config,
        mirror_dir=mirror,
        campaign_sha=ctx.identity_sha,
    )
    # Fresh runs start dropout identically. Resume restores its own exact RNG later.
    seed_everything(42)
    loader = BoundaryLoader(
        ctx.loaders["train"], trainer, time.monotonic() + wall_minutes * 60
    )
    previous = {
        sig: signal.signal(sig, loader.request_stop)
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    status = "completed_fixed_endpoint"
    started = time.monotonic()
    persist(
        ctx,
        f"{mode}/campaign.json",
        {
            "identity": ctx.identity,
            "identity_sha256": ctx.identity_sha,
            "initialization": audit,
            "resume": resume,
            "requested_epochs": extend or config.epochs,
            "wall_minutes": wall_minutes,
        },
    )
    try:
        trainer.fit(
            loader,
            ctx.stores["train"],
            ctx.loaders["val"],
            ctx.stores["val"],
            resume=checkpoint if resume else None,
            extend_to_epochs=extend,
        )
    except StopRequested:
        status = "stopped_at_group_boundary_resumable"
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    endpoint = run / f"validation_step_{trainer.step:06d}.json"
    result = {
        "status": status,
        "mode": mode,
        "step": trainer.step,
        "seen_feeds": trainer.seen_feeds,
        "epoch": trainer.epoch,
        "next_group": trainer.next_group,
        "elapsed_seconds": time.monotonic() - started,
        "last_checkpoint": str(checkpoint),
        "last_checkpoint_sha256": sha(checkpoint),
        "fixed_endpoint": json.loads(endpoint.read_text())
        if endpoint.exists()
        else None,
        "automatic_promotion": False,
        "automatic_refit": False,
    }
    persist(ctx, f"{mode}/status.json", result)
    print(json.dumps(result, indent=2), flush=True)
