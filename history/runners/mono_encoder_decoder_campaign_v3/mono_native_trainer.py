"""Single-GPU PyTorch trainer; complete feeds are the unit of optimization."""

import hashlib
import json
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path

import torch
from mono_monitoring import (
    RunLogger,
    activation_statistics,
    gradient_statistics,
    parameter_snapshot,
    shared_gradient_alignment,
    update_statistics,
)
from mono_ranker_model import prepare_batch
from torch import nn
from tqdm.auto import tqdm

from avito_ranker.checkpoint import (
    read_checkpoint,
    restore_rng,
    rng_state,
    save_checkpoint,
    source_digest,
)
from avito_ranker.config import TrainConfig
from avito_ranker.data import feed_progress
from avito_ranker.knots import knots_digest
from avito_ranker.objectives import feed_losses, ndcg_at_cutoffs


def _optimizer(model, config, device):
    embeddings = {
        id(parameter)
        for module in model.modules()
        if isinstance(module, nn.Embedding)
        for parameter in module.parameters(recurse=False)
    }
    decay, no_decay = [], []
    for parameter in model.parameters():
        destination = decay if parameter.ndim >= 2 and id(parameter) not in embeddings else no_decay
        destination.append(parameter)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=config.learning_rate,
        betas=config.betas,
        eps=config.adam_epsilon,
        fused=device.type == "cuda",
    )


def _lr_factor(progress, config):
    """Progress is data exposure in epochs; stopping early never rescales cosine."""
    horizon = config.schedule_epochs
    warmup = horizon * config.warmup_fraction
    if progress < warmup:
        return progress / max(warmup, 1e-12)
    position = min(1.0, max(0.0, (progress - warmup) / max(horizon - warmup, 1e-12)))
    return config.min_lr_ratio + (1 - config.min_lr_ratio) * (1 + math.cos(math.pi * position)) / 2


class Trainer:
    def __init__(self, model, knots, run_dir, config=None, device="cuda", mirror_dir=None):
        self.config = config or TrainConfig()
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.knots = knots
        self.run_dir = Path(run_dir)
        self.mirror_dir = Path(mirror_dir) if mirror_dir else None
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.step = self.seen_feeds = self.epoch = self.next_group = 0
        self.best_ndcg = -math.inf
        self.best_progress = None
        self.best_step = None
        self.best_model = None
        self.extensions = []
        self.logger = None
        self.data_signature = None
        self.optimizer = _optimizer(self.model, self.config, self.device)
        self.amp = self.config.bf16 and self.device.type == "cuda"
        if self.amp and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 was requested but is unsupported on this GPU.")
        # Keep the scoring head, PLE and DCNv2 FP32 matmuls out of TF32 as agreed.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp)

    def _metadata(self):
        return {
            "model": self.model.configuration(),
            "training": self.config.to_dict(),
            "knots_digest": knots_digest(self.knots),
            "data": self.data_signature,
            "trainable_parameters": sum(p.numel() for p in self.model.parameters()),
            "torch_version": torch.__version__,
            "device": str(self.device),
            "source_digest": source_digest(),
            "extensions": self.extensions,
            "validation_metric": "macro full NDCG on all val feeds; development proxy",
        }

    def _save(self, name):
        if name == "best.pt":
            payload = {
                "model": self.best_model,
                "knots": self.knots,
                "metadata": self._metadata(),
                "step": self.best_step,
                "best_ndcg": self.best_ndcg,
                "best_progress": self.best_progress,
                "inference_only": True,
            }
            save_checkpoint(payload, self.run_dir / name, self.mirror_dir)
            return
        payload = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "knots": self.knots,
            "metadata": self._metadata(),
            "rng": rng_state(),
            "step": self.step,
            "seen_feeds": self.seen_feeds,
            "epoch": self.epoch,
            "next_group": self.next_group,
            "best_ndcg": self.best_ndcg,
            "best_progress": self.best_progress,
            "best_step": self.best_step,
            "best_model": self.best_model,
        }
        save_checkpoint(payload, self.run_dir / name, self.mirror_dir)
        if self.mirror_dir and self.logger:
            self._mirror_logs()

    def _mirror_logs(self):
        self.mirror_dir.mkdir(parents=True, exist_ok=True)
        if self.logger.writer:
            self.logger.writer.flush()
        for name in ("metrics.jsonl", "recipe.json", "selection.json"):
            source = self.run_dir / name
            if source.exists():
                shutil.copy2(source, self.mirror_dir / name)
        if (self.run_dir / "tensorboard").exists():
            shutil.copytree(
                self.run_dir / "tensorboard",
                self.mirror_dir / "tensorboard",
                dirs_exist_ok=True,
            )

    def _resume(self, path, extend_to_epochs=None):
        saved = read_checkpoint(path)
        if saved.get("inference_only"):
            raise ValueError(
                "Resume from last.pt; best.pt contains selected inference weights only."
            )
        expected = self._metadata()
        for key in (
            "model",
            "training",
            "knots_digest",
            "data",
            "source_digest",
            "torch_version",
        ):
            # JSON canonicalization equates tuples restored as JSON lists.
            if json.dumps(saved["metadata"][key], sort_keys=True) != json.dumps(
                expected[key], sort_keys=True
            ):
                raise ValueError(f"Resume recipe mismatch: {key}")
        self.model.load_state_dict(saved["model"])
        self.optimizer.load_state_dict(saved["optimizer"])
        for key in (
            "step",
            "seen_feeds",
            "epoch",
            "next_group",
            "best_ndcg",
            "best_progress",
            "best_step",
            "best_model",
        ):
            setattr(self, key, saved[key])
        self.extensions = saved["metadata"].get("extensions", [])
        if extend_to_epochs is not None:
            if extend_to_epochs <= self.config.epochs:
                raise ValueError("The extended budget must exceed the saved epoch budget.")
            self.extensions.append(
                {
                    "from_step": self.step,
                    "previous_epochs": self.config.epochs,
                    "new_epochs": extend_to_epochs,
                    "schedule_epochs": self.config.schedule_epochs,
                    "lr_after_schedule": self.config.learning_rate * self.config.min_lr_ratio,
                }
            )
            self.config = replace(self.config, epochs=extend_to_epochs)
        restore_rng(saved["rng"])
        if self.best_model is not None:
            self._write_selection()
            self._save("best.pt")
        else:
            suffix = f"before_resume_{self.step}_{time.time_ns()}"
            for directory in (self.run_dir, self.mirror_dir):
                if directory is None:
                    continue
                for name in ("best.pt", "selection.json"):
                    artifact = directory / name
                    if artifact.exists():
                        artifact.rename(
                            artifact.with_name(f"{artifact.stem}_{suffix}{artifact.suffix}")
                        )

    def _write_selection(self):
        selection = {
            "best_step": self.best_step,
            "best_data_epochs": self.best_progress,
            "ndcg": self.best_ndcg,
            "schedule_epochs": self.config.schedule_epochs,
        }
        (self.run_dir / "selection.json").write_text(
            json.dumps(selection, indent=2), encoding="utf-8"
        )

    def fit(
        self,
        train_loader,
        train_store,
        val_loader=None,
        val_store=None,
        resume=None,
        extend_to_epochs=None,
    ):
        sampler = train_loader.batch_sampler
        train_store.validate_dataset(train_loader.dataset)
        if val_loader is not None:
            if val_store is None:
                raise ValueError("Supply the validation embedding store.")
            val_store.validate_dataset(val_loader.dataset)
            if not len(val_loader.batch_sampler.indices):
                raise ValueError("Validation selection must contain at least one feed.")
        eligible = len(sampler.indices)
        if not eligible or not sampler.training:
            raise ValueError("Training needs a sampler of informative feeds.")
        if sampler.logical_batch != self.config.logical_batch:
            raise ValueError("Sampler and trainer logical batch sizes differ.")
        if (val_loader is None) != (val_store is None):
            raise ValueError("Supply both validation loader and its embedding store.")
        self.data_signature = {
            "train": [m["fingerprint"] for m in train_loader.dataset.manifests],
            "eligible_feeds": eligible,
            "sampler": {
                "seed": sampler.seed,
                "logical_batch": sampler.logical_batch,
                "micro_batch": sampler.micro_batch,
                "attention_budget": sampler.attention_budget,
                "indices_digest": hashlib.sha256(sampler.indices.tobytes()).hexdigest(),
            },
            "validation": [m["fingerprint"] for m in val_loader.dataset.manifests]
            if val_loader is not None
            else [],
            "validation_indices_digest": hashlib.sha256(
                val_loader.batch_sampler.indices.tobytes()
            ).hexdigest()
            if val_loader is not None
            else None,
        }
        if not set(self.knots["sources"]).issubset(self.data_signature["train"]):
            raise ValueError(
                "Training data do not contain the train split used to fit these knots."
            )
        if extend_to_epochs is not None and resume is None:
            raise ValueError("Extending a run requires its last.pt checkpoint.")
        if resume:
            self._resume(resume, extend_to_epochs=extend_to_epochs)
        elif any((self.run_dir / name).exists() for name in ("last.pt", "metrics.jsonl")):
            raise FileExistsError(
                "This run already contains results. Resume last.pt or use a new run directory."
            )
        before_logging = rng_state()
        try:
            self.logger = RunLogger(
                self.run_dir,
                self.config,
                self._metadata(),
                self.step + 1 if resume else None,
            )
        finally:
            restore_rng(before_logging)
        stop_steps = math.ceil(self.config.epochs * sampler.groups_per_epoch)
        eval_steps = self.config.validate_every_steps
        progress_bar = tqdm(
            total=stop_steps,
            initial=self.step,
            desc="Train",
            unit="update",
            position=0,
            dynamic_ncols=True,
            mininterval=1.0,
        )
        try:
            while self.step < stop_steps:
                sampler.set_epoch(self.epoch, self.next_group)
                self.model.train()
                self._train_epoch(
                    train_loader,
                    train_store,
                    eligible,
                    stop_steps,
                    eval_steps,
                    val_loader,
                    val_store,
                    progress_bar,
                )
            self._save("last.pt")
            if self.mirror_dir:
                self._mirror_logs()
        finally:
            progress_bar.close()
            self.logger.close()
        return {
            "best_ndcg": self.best_ndcg if val_loader is not None else None,
            "best_data_epochs": self.best_progress,
            "completed_steps": self.step,
            "checkpoint": str(self.run_dir / ("best.pt" if val_loader is not None else "last.pt")),
        }

    def _train_epoch(
        self,
        loader,
        store,
        eligible,
        stop_steps,
        eval_steps,
        val_loader,
        val_store,
        progress_bar,
    ):
        self.optimizer.zero_grad(set_to_none=True)
        first_micro = True
        group_loss = torch.zeros((), device=self.device)
        diagnostics = {}
        progress_values = {}
        started = time.perf_counter()
        window_feeds = 0
        window_loss = torch.zeros((), device=self.device)
        for batch in loader:
            b = prepare_batch(batch, store)
            next_step = self.step + 1
            observe = next_step == 1 or next_step % self.config.diagnostics_every == 0
            conflict = next_step == 1 or next_step % self.config.conflict_every == 0
            self.model.diagnostics(observe and first_micro)
            with self._autocast():
                output = self.model(b, return_taps=conflict and first_micro)
                scores, taps = output if isinstance(output, tuple) else (output, None)
                losses = feed_losses(scores, b["target"], b["candidate_mask"])
                loss = losses.sum() / b["group_size"]
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite loss before update {next_step}; last checkpoint is unchanged."
                )
            if observe and first_micro:
                diagnostics.update(activation_statistics(self.model))
            if taps is not None:
                diagnostics.update(shared_gradient_alignment(loss, taps, self.model))
            loss.backward()
            group_loss += losses.detach().sum()
            first_micro = False
            if not b["group_end"]:
                continue

            if observe:
                diagnostics.update(gradient_statistics(self.model))
                before = parameter_snapshot(self.model)
            norm = nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip, error_if_nonfinite=True
            )
            exposure = (self.seen_feeds + b["group_size"]) / eligible
            lr = self.config.learning_rate * _lr_factor(exposure, self.config)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.step()
            if observe:
                diagnostics.update(update_statistics(self.model, before))
                del before
                diagnostics["optimizer/gradient_norm_before_clip"] = norm
                diagnostics["optimizer/clip_multiplier"] = min(
                    1.0, self.config.grad_clip / (float(norm) + 1e-6)
                )
                diagnostics["batch/candidate_padding_fraction"] = (
                    1 - b["candidate_mask"].float().mean()
                )
                diagnostics["batch/history_padding_fraction"] = 1 - b["history_mask"].float().mean()
                if self.device.type == "cuda":
                    diagnostics["system/peak_memory_gib"] = (
                        torch.cuda.max_memory_allocated(self.device) / 2**30
                    )
            self.optimizer.zero_grad(set_to_none=True)
            self.step += 1
            self.seen_feeds += b["group_size"]
            window_feeds += b["group_size"]
            window_loss += group_loss
            self.next_group = b["group"] + 1
            if self.next_group == loader.batch_sampler.groups_per_epoch:
                self.epoch += 1
                self.next_group = 0
            if self.step % self.config.log_every == 0 or self.step == stop_steps or observe:
                diagnostics.update(
                    {
                        "train/loss": window_loss / window_feeds,
                        "train/data_epochs": self.seen_feeds / eligible,
                        "optimizer/learning_rate": lr,
                        "system/feeds_per_second": window_feeds
                        / max(time.perf_counter() - started, 1e-9),
                    }
                )
                self.logger.scalars(diagnostics, self.step)
                progress_values.update(
                    epoch=f"{self.seen_feeds / eligible:.2f}/{self.config.epochs:g}",
                    loss=f"{float(diagnostics['train/loss']):.4f}",
                    lr=f"{lr:.2e}",
                )
                progress_bar.set_postfix(progress_values, refresh=False)
                window_feeds = 0
                window_loss.zero_()
                started = time.perf_counter()
            elif diagnostics:
                self.logger.scalars(diagnostics, self.step)
            diagnostics = {}
            progress_bar.update(1)
            validate = (
                self.step % eval_steps == 0 or self.next_group == 0 or self.step == stop_steps
            )
            if val_loader is not None and validate:
                evaluation_started = time.perf_counter()
                metrics = self.evaluate(val_loader, val_store, progress_position=1)
                self.logger.scalars(metrics, self.step)
                progress_values["val_ndcg"] = f"{metrics['validation/ndcg']:.5f}"
                progress_bar.set_postfix(progress_values, refresh=False)
                if metrics["validation/ndcg"] > self.best_ndcg:
                    self.best_ndcg = metrics["validation/ndcg"]
                    self.best_progress = self.seen_feeds / eligible
                    self.best_step = self.step
                    self.best_model = {
                        name: value.detach().cpu().clone()
                        for name, value in self.model.state_dict().items()
                    }
                    self._write_selection()
                    self._save("best.pt")
                self.model.train()
                started += time.perf_counter() - evaluation_started
            if (
                self.step == 1
                or self.step % self.config.checkpoint_every == 0
                or self.next_group == 0
            ):
                self._save("last.pt")
            first_micro = True
            group_loss.zero_()
            if self.step >= stop_steps:
                break

    @torch.no_grad()
    def evaluate(self, loader, store, progress_position=0):
        store.validate_dataset(loader.dataset)
        self.model.eval()
        self.model.diagnostics(False)
        sums = torch.zeros(5, device=self.device, dtype=torch.float64)
        segments = {
            name: torch.zeros(2, device=self.device, dtype=torch.float64)
            for name in (
                "history_empty",
                "history_1_64",
                "history_65_256",
                "missing_user_vector",
            )
        }
        for batch in feed_progress(loader, "Validation", position=progress_position, leave=False):
            b = prepare_batch(batch, store)
            with self._autocast():
                scores = self.model(b)
            if not torch.isfinite(scores[b["candidate_mask"]]).all():
                raise FloatingPointError("Nonfinite validation scores.")
            ndcg = ndcg_at_cutoffs(scores, b["target"], b["candidate_mask"])
            full = ndcg[None]
            sums[0] += full.sum()
            sums[1] += ndcg[10].sum()
            sums[2] += ndcg[30].sum()
            losses = feed_losses(scores, b["target"], b["candidate_mask"])
            sums[3] += losses.sum()
            sums[4] += len(losses)
            h = b["history_mask"].sum(1)
            masks = {
                "history_empty": h == 0,
                "history_1_64": (h > 0) & (h <= 64),
                "history_65_256": h > 64,
                "missing_user_vector": ~b["user_valid"],
            }
            for name, selected in masks.items():
                segments[name][0] += full[selected].sum()
                segments[name][1] += selected.sum()
        count = len(loader.batch_sampler.indices)
        result = {
            f"validation/{name}": float(sums[i] / count)
            for i, name in enumerate(("ndcg", "ndcg_at_10", "ndcg_at_30"))
        }
        if sums[4] > 0:
            result["validation/loss"] = float(sums[3] / sums[4])
        for name, (total, n) in segments.items():
            if n > 0:
                result[f"validation_segments/{name}/ndcg"] = float(total / n)
                result[f"validation_segments/{name}/feeds"] = float(n)
        return result
