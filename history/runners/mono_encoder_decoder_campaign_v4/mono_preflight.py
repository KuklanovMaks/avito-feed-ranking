"""Disposable real-group correctness, backend, full-validation and cost gate."""

import copy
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
from mono_ranker_model.features import prefix_address_repeat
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
                width = model.config.width
                q = torch.ones((2, 3, width), device=base.device)
                memory = torch.ones((2, 2, width), device=base.device)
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


def maximum_shape_batch(real, micro_batch):
    """Cycle valid positions into a cost-only shape; shared summaries stay synthetic."""
    cm, hm = real["candidate_mask"], real["history_mask"]
    eligible = ((cm.sum(1) >= 2) & hm.any(1)).nonzero(as_tuple=True)[0]
    if not len(eligible):
        raise ValueError(
            "Stress construction needs a feed with history and at least two candidates."
        )
    rows = eligible[torch.arange(micro_batch, device=cm.device) % len(eligible)]
    cp = torch.arange(300, device=cm.device)[None] % cm[rows].sum(1)[:, None]
    hp = torch.arange(256, device=hm.device)[None] % hm[rows].sum(1)[:, None]
    out = {}
    for key, value in real.items():
        if not torch.is_tensor(value) or value.ndim == 0:
            out[key] = value
            continue
        item = value.index_select(0, rows)
        if item.ndim >= 2 and candidate_field(key):
            positions = cp
        elif item.ndim >= 2 and key.startswith("history_"):
            positions = hp
        else:
            out[key] = item
            continue
        index = positions.reshape(*positions.shape, *([1] * (item.ndim - 2)))
        item = item.gather(1, index.expand(*positions.shape, *item.shape[2:]))
        out[key] = item
    out["candidate_mask"].fill_(True)
    out["history_mask"].fill_(True)
    out["history_prefix_repeat"] = prefix_address_repeat(
        out["history_index"], out["history_mask"]
    )
    out["target"].zero_()
    out["target"][:, 0] = 1
    return out


def prefix_checks(trainer):
    """Small raw-input counterfactual on the gate device, with a leaking control.

    No optimizer update: recompute native full-history auxiliary features, then
    test only the protected memory. Global candidate summaries may still change.
    """
    from avito_ranker.data import FeedIndex, collate_feeds
    from avito_ranker.preprocessing import _feed_arrays
    from avito_ranker.schema import ARRAY_LAYOUT

    rng = np.random.default_rng(617)
    rows = []
    for index, length in enumerate((12, 0)):
        rows.append(
            {
                "feed_id": index + 1,
                "user_id": index + 1,
                "timestamp": 100000 + index,
                "user_embedding": rng.integers(-100, 101, 128).tolist(),
                "item_id": [1, 2, 3, 4],
                "category_id": [1, 2, 3, 1],
                "item_id__embedding_idx": [20, 21, 22, 23],
                "target": [1, 0, 0, 0],
                "history__item_id": list(range(10, 10 + length)),
                "history__category_id": [1, 2, 3] * (length // 3),
                "history__event_type": [1, 2, 3] * (length // 3),
                "history__event_source": [1, 2, 3] * (length // 3),
                "history__item_id__embedding_idx": list(range(length)),
                **{f"f{i}": rng.random(4).tolist() for i in range(1, 6)},
            }
        )

    class SmallStore:
        device = trainer.device
        bank = torch.from_numpy(rng.integers(-127, 128, (32, 128), dtype=np.int8)).to(
            device
        )

        def gather(self, indices, _split):
            return (
                self.bank[indices.clamp_min(0)]
                .float()
                .masked_fill((indices < 0)[..., None], 0)
            )

    def encode(items):
        values = []
        for index, row in enumerate(items):
            arrays = _feed_arrays(row, 32, True)
            arrays = {
                k: np.asarray(v, dtype=ARRAY_LAYOUT[k][0]) for k, v in arrays.items()
            }
            arrays.update(split=0, reference=FeedIndex(index, 0, 4, True))
            values.append(arrays)
        return prepare_batch(collate_feeds(values), SmallStore())

    changed_rows = copy.deepcopy(rows)
    k = 3
    for name, value in (
        ("item_id", 10),
        ("item_id__embedding_idx", 0),
        ("category_id", 6),
        ("event_type", 8),
        ("event_source", 15),
    ):
        changed_rows[0][f"history__{name}"][k:] = [value] * (12 - k)
    model = trainer.model
    training, diagnostic = model.training, model.collect_diagnostics
    model.eval()
    model.diagnostics(False)
    try:
        with torch.autocast(device_type=trainer.device.type, enabled=False):
            before, after = encode(rows), encode(changed_rows)
            with torch.no_grad():
                a, b = model._history(before)[0], model._history(after)[0]
                torch.testing.assert_close(a[0, :k], b[0, :k], atol=1e-5, rtol=1e-5)
                delta = float((a[0, :k] - b[0, :k]).abs().max())
                aux_delta = float(
                    (before["history_aux"][0, :k, 1] - after["history_aux"][0, :k, 1])
                    .abs()
                    .max()
                )
                leaking_a = dict(
                    before, history_prefix_repeat=before["history_aux"][..., 1]
                )
                leaking_b = dict(
                    after, history_prefix_repeat=after["history_aux"][..., 1]
                )
                negative = float(
                    (
                        model._history(leaking_a)[0][0, :k]
                        - model._history(leaking_b)[0][0, :k]
                    )
                    .abs()
                    .max()
                )
                if aux_delta <= 0 or negative <= 1e-5:
                    raise ValueError(
                        "The prefix counterfactual did not exercise the original global multiplicity leak."
                    )
            vectors = before["history_vector"].detach().clone().requires_grad_(True)
            fresh = model._history(dict(before, history_vector=vectors))[0][0, :k]
            weight = torch.linspace(
                -1, 1, fresh.numel(), device=trainer.device
            ).reshape_as(fresh)
            gradient = torch.autograd.grad((fresh * weight).sum(), vectors)[0]
            tail_nonzero = int(torch.count_nonzero(gradient[0, k:]))
            fresh_norm = float(gradient[0, :k].norm())
            if tail_nonzero or not torch.isfinite(gradient).all() or fresh_norm <= 0:
                raise ValueError(
                    "The protected prefix has an old-tail gradient or lacks a live fresh-input route."
                )
    finally:
        model.train(training)
        model.diagnostics(diagnostic)
    return {
        "passed": True,
        "actual_cuda_execution": trainer.device.type == "cuda",
        "synthetic_raw_rows": 2,
        "fresh_k": k,
        "global_aux_recomputed_from_raw": True,
        "global_aux_delta": aux_delta,
        "protected_memory_max_abs_delta": delta,
        "global_aux_negative_control_delta": negative,
        "tail_gradient_nonzero": tail_nonzero,
        "fresh_vector_gradient_norm": fresh_norm,
        "fp32_atol": 1e-5,
        "fp32_rtol": 1e-5,
        "optimizer_updates": 0,
        "limit": "Synthetic native raw preprocessing on the actual gate device, not real-feed quality evidence. Only protected memory is invariant; global summaries and full scores may react to the tail. Negative control deliberately restores full-history multiplicity to the protected token.",
    }


def stress_update(trainer, real, config):
    """One complete worst-shape logical update, with ordinary Adam moments resident."""
    model = trainer.model
    missing = [
        name for name, p in model.named_parameters() if p not in trainer.optimizer.state
    ]
    if missing:
        raise ValueError(
            f"Ordinary warmup did not allocate every parameter's Adam state: {missing}"
        )
    resident_bytes = sum(
        v.numel() * v.element_size()
        for state in trainer.optimizer.state.values()
        for v in state.values()
        if torch.is_tensor(v)
    )
    stress = maximum_shape_batch(real, config.micro_batch)
    trainer.optimizer.zero_grad(set_to_none=True)
    sizes, diagnostics = [], {}
    for consumed in range(0, config.logical_batch, config.micro_batch):
        size = min(config.micro_batch, config.logical_batch - consumed)
        current = {
            k: v[:size] if torch.is_tensor(v) and v.ndim else v
            for k, v in stress.items()
        }
        model.diagnostics(consumed == 0)
        with trainer._autocast():
            output = model(current, return_taps=consumed == 0)
            scores = output[0] if consumed == 0 else output
            loss = (
                feed_losses(scores, current["target"], current["candidate_mask"]).sum()
                / config.logical_batch
            )
        if not torch.isfinite(scores).all() or not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite maximum-shape scores or loss.")
        if consumed == 0:
            diagnostics = activation_statistics(model)
            diagnostics.update(shared_gradient_alignment(loss, output[1], model))
            if any(not torch.isfinite(v).all() for v in diagnostics.values()):
                raise FloatingPointError(
                    "Nonfinite maximum-shape training diagnostics."
                )
        loss.backward()
        sizes.append(size)
        del current, output, scores, loss
    before = parameter_snapshot(model)
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), config.grad_clip, error_if_nonfinite=True
    )
    trainer.optimizer.step()
    updates = update_statistics(model, before)
    if (
        any(not torch.isfinite(v).all() for v in updates.values())
        or any(not torch.isfinite(p).all() for p in model.parameters())
        or any(
            not torch.isfinite(v).all()
            for state in trainer.optimizer.state.values()
            for v in state.values()
            if torch.is_tensor(v)
        )
    ):
        raise FloatingPointError(
            "Nonfinite maximum-shape parameter/Adam/update diagnostics."
        )
    trainer.optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return {
        "passed": True,
        "shape_B_M_H": [
            len(stress["candidate_mask"]),
            stress["candidate_mask"].shape[1],
            stress["history_mask"].shape[1],
        ],
        "logical_group_feeds": sum(sizes),
        "microbatch_sizes": sizes,
        "resident_adam_before_stress": True,
        "resident_adam_tensor_bytes": resident_bytes,
        "gradient_norm": float(norm),
        "synthetic_cost_only": True,
        "training_diagnostics_included": True,
        "weights_discarded": True,
        "limit": "Valid original positions are cycled; shared summaries are not rebuilt. Synthetic memory/finite-update probe, not a valid quality feed or additional training arm.",
    }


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
        report["prefix_checks"] = prefix_checks(trainer)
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
        report["maximum_shape_training_stress"] = stress_update(
            trainer, first, ctx.config
        )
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
            limits="No quality claim. All gate weights discarded. Forty warmup plus24timed whole groups, one separately profiled group, one full logical352 maximum-shape Adam/diagnostic stress with resident moments, and one actual full-validation pass. Root reviews timing/memory and chooses an operational emergency wall; CU monitoring has no quota.",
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
