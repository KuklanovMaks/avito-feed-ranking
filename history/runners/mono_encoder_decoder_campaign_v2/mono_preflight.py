"""Disposable real-group correctness, backend, full-validation and cost gate."""

import gc
import hashlib
import statistics
import time
import traceback
from contextlib import nullcontext

import numpy as np
import torch
from mono_common import ELIGIBLE, VAL, canonical_sha, fresh_model, persist, read
from mono_contract import write_cost
from mono_monitoring import (
    activation_statistics,
    parameter_snapshot,
    shared_gradient_alignment,
    update_statistics,
)
from mono_native_trainer import _lr_factor
from mono_ranker_model import prepare_batch
from mono_training import MonoTrainer, trainer_contract

from avito_ranker.checkpoint import seed_everything
from avito_ranker.data import feed_progress
from avito_ranker.objectives import feed_losses, ndcg_at_cutoffs

WARMUP_GROUPS, TIMED_GROUPS, GRADIENT_GROUPS = 40, 24, 3
REQUIRED = (
    [
        "category",
        "event_type",
        "event_source",
        "positions",
        "history_input",
        "history_input_norm",
        "semantic_projection",
        "numeric_projection",
        "metadata_projection",
        "numeric.candidate_ple",
        "numeric.shared_ple",
        "numeric.cross.0",
        "numeric.cross.1",
        "numeric.deep",
        "numeric.fusion",
        "numeric.summary_type",
        "numeric.summary_source",
        "history_encoder.norm",
        "candidate_decoder.norm",
        "head",
    ]
    + [
        f"history_encoder.blocks.{i}.{part}"
        for i in range(2)
        for part in ("attention", "ffn")
    ]
    + [
        f"candidate_decoder.blocks.{i}.{part}"
        for i in range(4)
        for part in ("cross_attention", "self_attention", "ffn")
    ]
)


def gradient_norms(model):
    result = {}
    for prefix in REQUIRED:
        gradients = [
            p.grad
            for n, p in model.named_parameters()
            if (n == prefix or n.startswith(prefix + ".")) and p.grad is not None
        ]
        square = sum(
            (g.float().square().sum() for g in gradients),
            torch.zeros((), device=next(model.parameters()).device),
        )
        result[prefix] = float(square.sqrt())
    return result


def candidate_field(key):
    return key.startswith("candidate_") or key in {
        "target",
        "item_id",
        "evidence",
        "pair_valid",
    }


def select_rows(batch, count):
    return {
        key: value[:count].clone() if torch.is_tensor(value) and value.ndim else value
        for key, value in batch.items()
    }


@torch.no_grad()
def mask_checks(trainer, real):
    """Bounded CUDA FP32 parity and H0 semantics, without altering trained state."""
    model = trainer.model
    model.eval()
    model.diagnostics(False)
    small = select_rows(real, min(4, len(real["candidate_mask"])))
    with torch.autocast(device_type=trainer.device.type, enabled=False):
        base = model(small)
        repeated = model(small)
        order = torch.arange(base.shape[1] - 1, -1, -1, device=base.device)
        permuted = {
            key: value.index_select(1, order)
            if torch.is_tensor(value) and value.ndim >= 2 and candidate_field(key)
            else value
            for key, value in small.items()
        }
        restored = model(permuted).index_select(1, order)
        torch.testing.assert_close(base, restored, atol=1e-4, rtol=1e-4)
        noisy = select_rows(small, len(base))
        for key, value in noisy.items():
            if not torch.is_tensor(value) or value.ndim < 2:
                continue
            if candidate_field(key):
                mask = ~noisy["candidate_mask"]
            elif key.startswith("history_"):
                mask = ~noisy["history_mask"]
            else:
                continue
            if key.endswith(("mask", "valid")) or key in {
                "target",
                "item_id",
                "pair_valid",
            }:
                continue
            if mask.any():
                value[mask] = 1
        padded = model(noisy)
        torch.testing.assert_close(base, padded, atol=1e-4, rtol=1e-4)
        # Direct block check with an artificial nonzero output bias proves that
        # H0 is zeroed AFTER projection, not merely by a zero initial bias.
        empty_checks = []
        for block in model.candidate_decoder.blocks:
            attention = block.cross_attention
            saved = attention.output.bias.detach().clone()
            try:
                attention.output.bias.fill_(0.25)
                q = torch.ones((2, 3, 256), device=base.device)
                memory = torch.ones((2, 2, 256), device=base.device)
                qm = torch.ones((2, 3), device=base.device, dtype=torch.bool)
                hm = torch.zeros((2, 2), device=base.device, dtype=torch.bool)
                update = attention(q, memory, qm, hm)
                if not torch.equal(update, torch.zeros_like(update)):
                    raise ValueError(
                        "H0 cross update was not zero after output projection."
                    )
                empty_checks.append(True)
            finally:
                attention.output.bias.copy_(saved)
        empty = select_rows(small, len(base))
        empty["history_mask"].zero_()
        empty["history_valid"].zero_()
        empty["history_vector"].zero_()
        empty["history_norm"].zero_()
        empty_scores = model(empty)
        metadata = select_rows(small, len(base))
        metadata["history_valid"].zero_()
        metadata["history_vector"].zero_()
        metadata["history_norm"].zero_()
        metadata_scores = model(metadata)
        if not all(
            torch.isfinite(x).all()
            for x in (base, restored, padded, empty_scores, metadata_scores)
        ):
            raise FloatingPointError("Nonfinite mask/empty/metadata-only smoke output.")
    return {
        "passed": True,
        "candidate_permutation_max_abs": float((base - restored).abs().max()),
        "padded_value_change_max_abs": float((base - padded).abs().max()),
        "repeated_native_scatter_max_abs": float((base - repeated).abs().max()),
        "fp32_atol": 1e-4,
        "fp32_rtol": 1e-4,
        "H0_after_projection_each_decoder": empty_checks,
        "limit": "Synthetic mask interventions check numerical behavior, not quality. Metadata-only/H0 smoke keeps unrelated prepared scalars fixed; feature recomputation and negative-cosine correctness are covered by the independently reviewed CPU model suite. Native category summary CUDA scatter can differ between evaluations; tolerance is fixed, not adapted to the result.",
    }


def maximum_shape_batch(real):
    """Cost-only tensor expansion; retains no training/evaluation meaning."""
    rows = torch.arange(64, device=real["candidate_mask"].device) % len(
        real["candidate_mask"]
    )
    out = {}
    for key, value in real.items():
        if not torch.is_tensor(value) or value.ndim == 0:
            out[key] = value
            continue
        item = value.index_select(0, rows)
        if item.ndim >= 2 and candidate_field(key):
            item = item.index_select(
                1, torch.arange(300, device=item.device) % item.shape[1]
            )
        elif item.ndim >= 2 and key.startswith("history_"):
            item = item.index_select(
                1, torch.arange(256, device=item.device) % item.shape[1]
            )
        out[key] = item
    for key in (
        "candidate_mask",
        "candidate_valid",
        "pair_valid",
        "history_mask",
        "history_valid",
        "user_valid",
    ):
        out[key].fill_(True)
    out["target"].zero_()
    out["target"][:, 0] = 1
    return out


class GroupLoop:
    def __init__(self, ctx, trainer, iterator, first_raw):
        self.ctx, self.trainer, self.iterator = ctx, trainer, iterator
        self.raw = first_raw
        self.completed, self.seen = 0, 0
        self.shapes, self.feed_ids = [], []

    def update(self, collect_gradients=False, profiling=False):
        from torch.profiler import record_function

        scope = record_function if profiling else lambda _: nullcontext()
        trainer, model = self.trainer, self.trainer.model
        started = time.perf_counter()
        total_loss = torch.zeros((), device=trainer.device)
        while True:
            with scope("mono/data_wait"):
                raw = self.raw if self.raw is not None else next(self.iterator)
            self.raw = None
            with scope("mono/prepare_batch"):
                b = prepare_batch(raw, self.ctx.stores["train"])
            self.shapes.append(
                [
                    len(b["feed_id"]),
                    b["candidate_mask"].shape[1],
                    b["history_mask"].shape[1],
                ]
            )
            self.feed_ids.extend(raw["feed_id"].tolist())
            with scope("mono/forward_loss"), trainer._autocast():
                scores = model(b)
                losses = feed_losses(scores, b["target"], b["candidate_mask"])
                loss = losses.sum() / b["group_size"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite ordinary gate loss.")
            with scope("mono/backward"):
                loss.backward()
            total_loss += losses.detach().sum()
            if b["group_end"]:
                gradients = gradient_norms(model) if collect_gradients else None
                with scope("mono/optimizer"):
                    norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        self.ctx.config.grad_clip,
                        error_if_nonfinite=True,
                    )
                    self.seen += b["group_size"]
                    for group in trainer.optimizer.param_groups:
                        group["lr"] = self.ctx.config.learning_rate * _lr_factor(
                            self.seen / ELIGIBLE, self.ctx.config
                        )
                    trainer.optimizer.step()
                    trainer.optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                self.completed += 1
                return {
                    "seconds": seconds,
                    "loss": float(total_loss) / b["group_size"],
                    "gradient_norm": float(norm),
                    "required_gradients": gradients,
                }


def profile_one_group(loop):
    from torch.profiler import ProfilerActivity, profile

    started = time.perf_counter()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        profile_memory=False,
    ) as profiler:
        loop.update(profiling=True)
    operator_keys = sorted(
        {
            e.key
            for e in profiler.key_averages()
            if any(
                word in e.key.lower()
                for word in (
                    "scaled_dot_product",
                    "flash_attention",
                    "efficient_attention",
                )
            )
        }
    )
    kernel_keys = sorted(
        {
            e.name
            for e in profiler.events()
            if "CUDA" in str(e.device_type)
            and any(
                word in e.name.lower()
                for word in ("attention", "flash", "fmha", "softmax")
            )
        }
    )
    if not operator_keys:
        raise ValueError("Profiler did not capture the expected SDPA operators.")
    regions = {
        e.key: {
            "calls": e.count,
            "cpu_total_ms": e.cpu_time_total / 1000,
            "cpu_self_ms": e.self_cpu_time_total / 1000,
            "device_total_ms": getattr(e, "device_time_total", 0) / 1000,
        }
        for e in profiler.key_averages()
        if e.key.startswith("mono/")
    }
    return {
        "ordinary_logical_groups": 1,
        "outside_timing_sample": True,
        "seconds_with_profiler": time.perf_counter() - started,
        "sdpa_operator_keys": operator_keys,
        "attention_cuda_kernel_names": kernel_keys[:80],
        "kernel_name_count": len(kernel_keys),
        "regions": regions,
        "limit": "Observed dispatch and region totals on one profiled training group, outside ordinary timing. Region CPU/device totals are not an additive wall-clock decomposition; data_wait excludes prefetched worker CPU execution. No backend/cache bottleneck is inferred only from enabled flags.",
    }


@torch.no_grad()
def validation_timing(ctx, trainer):
    trainer.model.eval()
    trainer.model.diagnostics(False)
    torch.cuda.synchronize()
    started = time.perf_counter()
    count, batches = 0, 0
    for raw in feed_progress(ctx.loaders["val"], "Gate full validation", leave=False):
        b = prepare_batch(raw, ctx.stores["val"])
        with trainer._autocast():
            scores = trainer.model(b)
        metric = ndcg_at_cutoffs(scores, b["target"], b["candidate_mask"])
        losses = feed_losses(scores, b["target"], b["candidate_mask"])
        if not torch.isfinite(metric[None]).all() or not torch.isfinite(losses).all():
            raise FloatingPointError("Nonfinite validation timing smoke output.")
        count += len(b["feed_id"])
        batches += 1
    torch.cuda.synchronize()
    if count != VAL:
        raise ValueError("The full validation timing did not cover14423 feeds.")
    return {
        "feeds": count,
        "batches": batches,
        "seconds": time.perf_counter() - started,
        "quality_not_reported": True,
        "weights_discarded": True,
    }


def run_preflight(ctx):
    report = {
        "status": "running",
        "identity_sha256": ctx.identity_sha,
        "gpu": torch.cuda.get_device_name(0),
        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "cu_per_hour_observed_by_root": ctx.args.cu_per_hour,
        "weights_reused": False,
    }
    persist(ctx, "preflight.json", report)
    try:
        model, audit = fresh_model(ctx)
        if canonical_sha(audit) != canonical_sha(read(ctx.run / "initialization.json")):
            raise ValueError("CUDA worker factory differs from CPU preparation.")
        trainer = MonoTrainer(
            model,
            ctx.knots,
            ctx.run / "disposable_gate",
            config=ctx.config,
            contract=trainer_contract(ctx),
        )
        report["initialization"] = audit
        seed_everything(42)
        ctx.loaders["train"].batch_sampler.set_epoch(0, 0)
        iterator = iter(ctx.loaders["train"])
        first_raw = next(iterator)
        first = prepare_batch(first_raw, ctx.stores["train"])
        report["mask_checks"] = mask_checks(trainer, first)
        model.train()
        model.diagnostics(False)
        trainer.optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        seed_everything(42)
        loop = GroupLoop(ctx, trainer, iterator, first_raw)
        records = []
        for group in range(WARMUP_GROUPS + TIMED_GROUPS):
            records.append(loop.update(collect_gradients=group < GRADIENT_GROUPS))
            if (group + 1) % 8 == 0:
                print(
                    f"[gate] ordinary_group={group + 1}/{WARMUP_GROUPS + TIMED_GROUPS}",
                    flush=True,
                )
        gradients = [row["required_gradients"] for row in records[:GRADIENT_GROUPS]]
        maxima = {key: max(row[key] for row in gradients) for key in REQUIRED}
        if any(not np.isfinite(v) or v <= 0 for v in maxima.values()):
            raise ValueError(
                f"A required mono group has no finite task gradient: {maxima}"
            )
        timed = [row["seconds"] for row in records[WARMUP_GROUPS:]]
        trend = statistics.median(timed[:12]) / statistics.median(timed[12:])
        report.update(
            required_route_gradient_maxima=maxima,
            gradient_norms_by_group=gradients,
            ordinary_records=records,
            ordinary_groups={
                "warmup_groups": WARMUP_GROUPS,
                "seconds": timed,
                "mean_seconds": statistics.mean(timed),
                "median_seconds": statistics.median(timed),
                "first_over_last_half_median": trend,
                "timing_stable": 0.8 <= trend <= 1.2,
            },
            active_stage="backend_profile",
        )
        persist(ctx, "preflight.json", report)
        report["actual_backend_profile"] = profile_one_group(loop)
        report["real_micro_shapes_B_M_H"] = loop.shapes
        report["feed_order_sha256"] = hashlib.sha256(
            np.asarray(loop.feed_ids, dtype=np.int32).tobytes()
        ).hexdigest()
        report["active_stage"] = "maximum_shape_training"
        persist(ctx, "preflight.json", report)
        stress = maximum_shape_batch(first)
        model.diagnostics(True)
        with trainer._autocast():
            scores, taps = model(stress, return_taps=True)
            loss = feed_losses(
                scores, stress["target"], stress["candidate_mask"]
            ).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite maximum-shape loss.")
        diagnostics = activation_statistics(model)
        diagnostics.update(shared_gradient_alignment(loss, taps, model))
        if any(not torch.isfinite(v).all() for v in diagnostics.values()):
            raise FloatingPointError("Nonfinite maximum-shape training diagnostics.")
        loss.backward()
        before = parameter_snapshot(model)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), ctx.config.grad_clip, error_if_nonfinite=True
        )
        trainer.optimizer.step()
        updates = update_statistics(model, before)
        if any(not torch.isfinite(v).all() for v in updates.values()):
            raise FloatingPointError("Nonfinite maximum-shape update diagnostics.")
        trainer.optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        report["maximum_shape_training_stress"] = {
            "passed": True,
            "shape_B_M_H": [64, 300, 256],
            "gradient_norm": float(norm),
            "synthetic_cost_only": True,
            "training_diagnostics_included": True,
            "weights_discarded": True,
        }
        del stress, scores, loss, taps, before, diagnostics, updates
        model.diagnostics(False)
        report["active_stage"] = "full_validation_timing"
        persist(ctx, "preflight.json", report)
        validation = validation_timing(ctx, trainer)
        report.update(
            validation_timing=validation,
            validation_seconds_measured=validation["seconds"],
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            status="passed",
            active_stage="complete",
            limits="No quality claim. All gate weights discarded. Forty warmup plus24timed whole groups, one separately profiled group, maximum-shape Adam/diagnostic stress and one actual full-validation pass. Root must separately admit the full three-epoch cost and current budget.",
        )
        persist(ctx, "preflight.json", report)
        write_cost(ctx, report)
        del first, trainer, model, iterator, loop
        gc.collect()
        torch.cuda.empty_cache()
    except BaseException as error:
        report.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
        )
        persist(ctx, "preflight.json", report)
        raise
