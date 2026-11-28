"""Native update algorithm with explicit mono features and owned checkpoint metadata."""

import json
import os
import signal
import time

import numpy as np
import torch
from mono_common import (
    ELIGIBLE,
    END,
    MODE,
    atomic_json,
    canonical_sha,
    fresh_model,
    mirror_file,
    persist,
    read,
    sha,
)
from mono_native_trainer import Trainer
from mono_ranker_model import prepare_batch

from avito_ranker.checkpoint import read_checkpoint, seed_everything
from avito_ranker.data import feed_progress
from avito_ranker.objectives import feed_losses, ndcg_at_cutoffs


class StopRequested(Exception):
    """The last complete logical group has been saved and mirrored."""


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


class MonoTrainer(Trainer):
    def __init__(self, *args, contract, **kwargs):
        self.contract = contract
        self.endpoint_callback = None
        super().__init__(*args, **kwargs)

    def _metadata(self):
        names = {id(p): n for n, p in self.model.named_parameters()}
        return {
            **super()._metadata(),
            **self.contract,
            "model_factory": "mono_encoder_decoder_v1.build_fresh_model",
            "optimizer_parameter_names": [
                [names[id(p)] for p in group["params"]]
                for group in self.optimizer.param_groups
            ],
        }

    def _resume(self, path, extend_to_epochs=None):
        if extend_to_epochs is not None:
            raise ValueError("The mono campaign has a fixed three-epoch endpoint.")
        saved = read_checkpoint(path)
        expected = self._metadata()
        for key in (*self.contract, "model_factory", "optimizer_parameter_names"):
            if canonical_sha(saved["metadata"][key]) != canonical_sha(expected[key]):
                raise ValueError(f"Standalone resume mismatch: {key}")
        del saved
        return super()._resume(path)

    def _save(self, name):
        super()._save(name)
        if self.mirror_dir and sha(self.run_dir / name) != sha(self.mirror_dir / name):
            raise OSError(f"Persistent checkpoint checksum mismatch: {name}")
        if name == "last.pt" and self.step in (17906, 26859) and self.endpoint_callback:
            self.endpoint_callback(self.step // 8953)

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
            "mono_campaign_sha256": self.contract["mono_campaign_sha256"],
            "endpoint_kind": "full_epoch" if self.next_group == 0 else "intermediate",
        }
        atomic_json(self.run_dir / f"{stem}.json", report)
        if self.mirror_dir:
            for artifact in (path, path.with_suffix(".json")):
                mirror_file(artifact, self.run_dir, self.mirror_dir)
        if self.step == 17906:
            self._save("epoch2.pt")
        return metrics


def trainer_contract(ctx):
    return {
        "mono_campaign_sha256": ctx.identity_sha,
        "model_source_sha256": ctx.identity["model_source_sha256"],
        "runner_source_sha256": ctx.identity["runner_sha256"],
    }


def run_training(ctx, gate):
    from mono_contract import compare, refuse_terminal, restore_own_last

    refuse_terminal(ctx)
    run, mirror = ctx.run / MODE, ctx.mirror / MODE
    resume = ctx.args.action == "resume"
    if not resume and any(
        (root / name).exists()
        for root in (run, mirror)
        for name in ("last.pt", "metrics.jsonl", "status.json", "campaign.json")
    ):
        raise FileExistsError("Mono outputs exist; use explicit own-LAST recovery.")
    checkpoint = restore_own_last(ctx) if resume else run / "last.pt"
    model, initialization = fresh_model(ctx)
    if canonical_sha(initialization) != canonical_sha(gate["initialization"]):
        raise ValueError("Fresh initialization differs from the disposable CUDA gate.")
    trainer = MonoTrainer(
        model,
        ctx.knots,
        run,
        config=ctx.config,
        mirror_dir=mirror,
        contract=trainer_contract(ctx),
    )
    trainer.endpoint_callback = lambda epoch: compare(ctx, epoch)
    seed_everything(42)
    loader = BoundaryLoader(
        ctx.loaders["train"], trainer, time.monotonic() + ctx.args.wall_minutes * 60
    )
    previous = {
        sig: signal.signal(sig, loader.request_stop)
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    persist(
        ctx,
        f"{MODE}/campaign.json",
        {
            "identity": ctx.identity,
            "identity_sha256": ctx.identity_sha,
            "initialization": initialization,
            "resume": resume,
            "requested_epochs": 3.0,
            "wall_minutes": ctx.args.wall_minutes,
        },
    )
    status, started = "completed_fixed_endpoint", time.monotonic()
    try:
        trainer.fit(
            loader,
            ctx.stores["train"],
            ctx.loaders["val"],
            ctx.stores["val"],
            resume=checkpoint if resume else None,
        )
    except StopRequested:
        status = "stopped_at_group_boundary_resumable"
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    cursor = (trainer.step, trainer.seen_feeds, trainer.epoch, trainer.next_group)
    if status == "completed_fixed_endpoint" and cursor != (END, 3 * ELIGIBLE, 3, 0):
        raise ValueError("Native loop did not reach the exact three-epoch endpoint.")
    for epoch in (2, 3):
        if (run / f"validation_step_{epoch * 8953:06d}.json").is_file():
            compare(ctx, epoch)
    endpoint = run / f"validation_step_{trainer.step:06d}.json"
    result = {
        "status": status,
        "step": trainer.step,
        "seen_feeds": trainer.seen_feeds,
        "epoch": trainer.epoch,
        "next_group": trainer.next_group,
        "elapsed_seconds": time.monotonic() - started,
        "last_checkpoint_sha256": sha(checkpoint),
        "fixed_endpoint": read(endpoint) if endpoint.exists() else None,
        "automatic_promotion": False,
        "automatic_refit": False,
    }
    persist(ctx, f"{MODE}/status.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result
