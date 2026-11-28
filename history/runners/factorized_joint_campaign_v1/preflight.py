"""Separate gradient gates, warmup and ordinary update timing; discard every model."""

import gc
import hashlib
import json
import statistics
import time
import traceback
from contextlib import contextmanager

import numpy as np
import torch
from common import (
    MODES,
    TRAIN_MODES,
    canonical_sha,
    fresh_model,
    frozen_reference_model,
    persist,
)

from avito_ranker.checkpoint import seed_everything
from avito_ranker.features import prepare_batch
from avito_ranker.monitoring import (
    activation_statistics,
    parameter_snapshot,
    shared_gradient_alignment,
    update_statistics,
)
from avito_ranker.objectives import feed_losses, ndcg_at_cutoffs
from avito_ranker.trainer import Trainer, _lr_factor

GATE_UPDATES = 3
WARMUP_UPDATES = 2
TIMED_UPDATES = 8


@contextmanager
def shared_summary_eval(model, captured, replay=False):
    """Scope the diagnostic override to no-grad evaluation, restoring native training."""
    numeric = model.numeric
    name = "category_event_summary"
    sentinel = object()
    previous = vars(numeric).get(name, sentinel)
    native = getattr(numeric, name)

    def replacement(*args, **kwargs):
        if torch.is_grad_enabled() or model.training:
            raise RuntimeError("Summary replay is restricted to no-grad evaluation.")
        if replay:
            if len(captured) != 1 or captured[0].shape != (len(args[1]), 32):
                raise ValueError(
                    "The shared initial summary has a different candidate layout."
                )
            return captured[0]
        value = native(*args, **kwargs)
        captured.append(value.detach().clone())
        return value

    setattr(numeric, name, replacement)
    try:
        yield
    finally:
        if previous is sentinel:
            delattr(numeric, name)
        else:
            setattr(numeric, name, previous)


@torch.no_grad()
def initial_scores(trainer, batch):
    with trainer._autocast():
        scores = trainer.model(batch)[batch["candidate_mask"]].float().cpu()
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Nonfinite initial scores.")
    return scores


@contextmanager
def profile_stage(records, name, enabled):
    """Profile only the last warmup update, outside the throughput sample."""
    if not enabled:
        yield
        return
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    began = time.perf_counter()
    start.record()
    yield
    end.record()
    records.append((name, time.perf_counter() - began, start, end))


def gradient_norms(model, required):
    squares, finite = {}, []
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        finite.append(torch.isfinite(parameter.grad).all())
        prefixes = {name.split(".")[0]}
        prefixes.update(
            key for key in required if name == key or name.startswith(key + ".")
        )
        norm_squared = parameter.grad.float().square().sum()
        for prefix in prefixes:
            squares[prefix] = squares.get(prefix, 0.0) + norm_squared
    if not torch.stack(finite).all():
        raise FloatingPointError("Nonfinite parameter gradients.")
    return {name: value.sqrt().item() for name, value in squares.items()}


def required_routes(mode):
    required = [
        "head",
        "numeric",
        "candidate_adapter",
        "item_adapter",
        "candidate_encoder",
        "context_projection",
        "context_head",
        "numeric.summary_type",
        "numeric.summary_source",
    ]
    if mode in {"factorized_history", "factorized_joint"}:
        required.extend(
            "factorized_history." + name
            for name in (
                "semantic_query",
                "semantic_key",
                "metadata_query",
                "metadata_key",
                "raw_similarity_weight",
                "gate_bias",
                "output",
            )
        )
    else:
        required.append("readout")
    if mode in {"field_numeric", "factorized_joint"}:
        required.extend(
            "numeric." + name
            for name in (
                "numeric_fields",
                "metadata_fields",
                "semantic_fields",
                "field_mlp",
            )
        )
    return required


def validate_real_batch(batch, scores):
    mask, history = batch["candidate_mask"], batch["history_mask"]
    if (
        mask.dtype != torch.bool
        or history.dtype != torch.bool
        or scores.shape != mask.shape
        or not mask.any(1).all()
        or not torch.isin(
            batch["target"][mask], batch["target"].new_tensor([0, 1])
        ).all()
        or (batch["candidate_valid"] & ~mask).any()
        or (batch["history_valid"] & ~history).any()
        or not torch.isfinite(scores).all()
        or torch.count_nonzero(scores[~mask])
    ):
        raise ValueError(
            "Real-batch labels, masks, output shape or padded scores are invalid."
        )
    return {
        "feeds": len(mask),
        "candidates": int(mask.sum()),
        "events": int(history.sum()),
        "metadata_only_events": int((history & ~batch["history_valid"]).sum()),
        "empty_history_feeds": int((~history.any(1)).sum()),
    }


@torch.no_grad()
def compare_frozen_control(ctx, trainer, batch, audit):
    """Exact fresh parameters and exact eval with only scatter jitter held constant."""
    reference, original_audit = frozen_reference_model(ctx)
    reference_state, actual = reference.state_dict(), trainer.model.state_dict()
    if set(reference_state) != set(actual) or any(
        not torch.equal(value.cpu(), actual[name].cpu())
        for name, value in reference_state.items()
    ):
        raise ValueError("Signal control is not the exact frozen compact state.")
    if (
        audit["routing_reference"] != original_audit
        or original_audit != ctx.identity["reused_control"]["initialization"]
    ):
        raise ValueError(
            "Signal control does not reproduce frozen initialization provenance."
        )
    reference = reference.to(trainer.device).eval()
    captured = []
    with shared_summary_eval(reference, captured), trainer._autocast():
        expected = reference(batch)[batch["candidate_mask"]].float().cpu()
    native = initial_scores(trainer, batch)
    with shared_summary_eval(trainer.model, captured, replay=True):
        replay = initial_scores(trainer, batch)
    if not torch.equal(expected, replay):
        raise ValueError(
            "Signal control differs from frozen compact with shared summary."
        )
    result = {
        "all_state_tensors_exact_equal": True,
        "initialization_provenance_exact_equal": True,
        "shared_summary_scores_exact_equal": True,
        "native_scores_exact_equal": torch.equal(expected, native),
        "native_scores_max_abs_delta": float((expected - native).abs().max()),
        "summary_override_restored": "category_event_summary"
        not in vars(trainer.model.numeric),
    }
    del reference, reference_state, actual, captured
    gc.collect()
    torch.cuda.empty_cache()
    return result


@torch.no_grad()
def validation_smoke(ctx, trainer):
    """Warm workers once, then time eight full real microbatches and both metrics/loss."""
    trainer.model.eval()
    torch.cuda.synchronize()
    started = time.perf_counter()
    iterator = iter(ctx.loaders["val"])
    elapsed, feeds = [], []
    for _ in range(1 + TIMED_UPDATES):
        batch = next(iterator)
        b = prepare_batch(batch, ctx.stores["val"])
        with trainer._autocast():
            scores = trainer.model(b)
        metrics = ndcg_at_cutoffs(scores, b["target"], b["candidate_mask"])
        losses = feed_losses(scores, b["target"], b["candidate_mask"])
        if (
            not torch.isfinite(scores[b["candidate_mask"]]).all()
            or not torch.isfinite(metrics[None]).all()
            or not torch.isfinite(losses).all()
        ):
            raise FloatingPointError("Validation metric smoke check failed.")
        torch.cuda.synchronize()
        now = time.perf_counter()
        elapsed.append(now - started)
        feeds.append(len(batch["feed_id"]))
        started = now
    seconds_per_feed = sum(elapsed[1:]) / sum(feeds[1:])
    return {
        "warmup_batch_seconds_including_worker_start": elapsed[0],
        "timed_batch_seconds": elapsed[1:],
        "timed_batch_feeds": feeds[1:],
        "full_validation_seconds_extrapolated": (
            seconds_per_feed * (len(ctx.datasets["val"]) - feeds[0]) + elapsed[0]
        ),
        "note": "Eight actual batches after worker warmup; not a measured full pass, excludes per-feed export I/O.",
    }


def _run_preflight(ctx, cu_per_hour):
    if cu_per_hour <= 0:
        raise ValueError("Supply the currently displayed positive CU/hour rate.")
    report = {
        "status": "running",
        "identity": ctx.identity,
        "identity_sha256": ctx.identity_sha,
        "gpu": torch.cuda.get_device_name(),
        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "cu_per_hour": cu_per_hour,
        "modes": {},
        "note": "Steady timing excludes gradient gates and warmup; early groups do not prove worst-case memory.",
        "gradient_gate_updates_per_mode": GATE_UPDATES,
        "ordinary_warmup_updates_per_mode": WARMUP_UPDATES,
        "ordinary_timed_updates_per_mode": TIMED_UPDATES,
        "disposable_updates_per_mode": GATE_UPDATES + WARMUP_UPDATES + TIMED_UPDATES,
        "preflight_weights_reused": False,
    }
    persist(ctx, "preflight.json", report)
    reference_audit, reference_layout = None, None
    for mode in MODES:
        report.update(active_mode=mode, active_stage="initial_scores")
        persist(ctx, "preflight.json", report)
        model, audit = fresh_model(ctx, mode)
        original_initializations = ctx.identity["original_initializations"]
        if mode in original_initializations and canonical_sha(audit) != canonical_sha(
            original_initializations[mode]
        ):
            raise ValueError(
                "Fresh H/F initialization differs from the completed factorial cell."
            )
        if mode == "factorized_joint" and canonical_sha(
            audit["parent_initializations"]
        ) != canonical_sha(original_initializations):
            raise ValueError(
                "Joint components differ from independently initialized original H/F."
            )
        trainer = Trainer(
            model, ctx.knots, ctx.run / "preflight_disposable" / mode, config=ctx.config
        )
        seed_everything(42)
        loader = ctx.loaders["train"]
        loader.batch_sampler.set_epoch(0, 0)
        iterator = iter(loader)
        first_batch = next(iterator)
        layout = {
            name: first_batch[name] for name in ("feed_id", "item_id", "history_index")
        }
        if mode == "control":
            reference_layout = {name: value.clone() for name, value in layout.items()}
        elif any(
            not torch.equal(value, reference_layout[name])
            for name, value in layout.items()
        ):
            raise ValueError(
                "Initial diagnostic feed/candidate/history order differs from control."
            )
        first = prepare_batch(first_batch, ctx.stores["train"])
        model.eval()
        control_parity = None
        if mode == "control":
            reference_audit = audit
            control_parity = compare_frozen_control(ctx, trainer, first, audit)
        if torch.count_nonzero(model.context_head[-1].weight).item():
            raise ValueError("Compact context correction must start at zero.")
        with torch.no_grad(), trainer._autocast():
            initial = model(first)
        input_counts = validate_real_batch(first, initial)
        if audit["reference_state_sha256"] != reference_audit["reference_state_sha256"]:
            raise ValueError(
                "Architectures do not share the same fresh reference initialization."
            )
        report["active_stage"] = "gradient_gates_warmup_and_timing"
        persist(ctx, "preflight.json", report)
        del first, initial
        required = required_routes(mode)
        seed_everything(42)
        model.train()
        optimizer = trainer.optimizer
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        elapsed, gradients, losses, shapes, feed_ids, profiles = [], [], [], [], [], []
        group_loss = torch.zeros((), device="cuda")
        first_micro, completed, loader_wait, profile_loader_wait = True, 0, 0.0, 0.0
        timed_start = GATE_UPDATES + WARMUP_UPDATES
        batch = first_batch
        while completed < timed_start + TIMED_UPDATES:
            profile = completed == timed_start - 1
            if profile:
                profile_loader_wait += loader_wait
            feed_ids.extend(batch["feed_id"].tolist())
            with profile_stage(profiles, "prepare", profile):
                b = prepare_batch(batch, ctx.stores["train"])
            shapes.append(
                [
                    len(b["feed_id"]),
                    b["candidate_mask"].shape[1],
                    b["history_mask"].shape[1],
                ]
            )
            observe = completed == 0
            model.diagnostics(observe and first_micro)
            with profile_stage(profiles, "forward_backward", profile):
                with trainer._autocast():
                    output = model(b, return_taps=observe and first_micro)
                    scores, taps = (
                        output if isinstance(output, tuple) else (output, None)
                    )
                    per_feed = feed_losses(scores, b["target"], b["candidate_mask"])
                    loss = per_feed.sum() / b["group_size"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss: {mode}")
                if observe and first_micro:
                    activation_statistics(model)
                    shared_gradient_alignment(loss, taps, model)
                loss.backward()
                group_loss += per_feed.detach().sum()
            first_micro = False
            if b["group_end"]:
                if completed < GATE_UPDATES:
                    gradients.append(gradient_norms(model, required))
                before = parameter_snapshot(model) if observe else None
                with profile_stage(profiles, "clip_and_optimizer", profile):
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        ctx.config.grad_clip,
                        error_if_nonfinite=True,
                    )
                    exposure = (
                        (completed + 1)
                        * b["group_size"]
                        / len(loader.batch_sampler.indices)
                    )
                    lr = ctx.config.learning_rate * _lr_factor(exposure, ctx.config)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.step()
                if observe:
                    update_statistics(model, before)
                    del before
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                now = time.perf_counter()
                elapsed.append(now - started)
                started = now
                losses.append(group_loss.item() / b["group_size"])
                group_loss.zero_()
                first_micro = True
                completed += 1
            if completed < timed_start + TIMED_UPDATES:
                wait_started = time.perf_counter()
                batch = next(iterator)
                loader_wait = time.perf_counter() - wait_started
        maximum = {key: max(row.get(key, 0.0) for row in gradients) for key in required}
        if any(value <= 0 or not np.isfinite(value) for value in maximum.values()):
            raise ValueError(
                f"A required route did not receive finite nonzero gradients: {maximum}"
            )
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        report["active_stage"] = "validation_smoke"
        persist(ctx, "preflight.json", report)
        validation_timing = validation_smoke(ctx, trainer)
        full_validation_estimate = validation_timing[
            "full_validation_seconds_extrapolated"
        ]
        timed_seconds = elapsed[timed_start:]
        warm_seconds = statistics.median(timed_seconds)
        mean_seconds = statistics.mean(timed_seconds)
        trend = statistics.median(timed_seconds[:4]) / statistics.median(
            timed_seconds[4:]
        )
        stable_timing = 0.8 <= trend <= 1.2
        train_seconds = (
            mean_seconds * ctx.identity["groups_per_epoch"] if stable_timing else None
        )
        arm = {
            "initialization": audit,
            "frozen_control_parity": control_parity,
            "initial_input_counts": input_counts,
            "initial_gate_note": "Only control must equal frozen routing late_compact; new encoder architectures have different initial functions. Summary replay is eval/no-grad only and restored before training.",
            "update_seconds": elapsed,
            "gradient_gate_update_seconds": elapsed[:GATE_UPDATES],
            "ordinary_warmup_update_seconds": elapsed[GATE_UPDATES:timed_start],
            "ordinary_timed_update_seconds": timed_seconds,
            "median_warm_update_seconds": warm_seconds,
            "mean_ordinary_update_seconds": mean_seconds,
            "epoch_estimate_basis": "Mean of eight ordinary groups, only when first-half/last-half median ratio is within0.8..1.2. Unstable warmup gives no epoch-cost estimate.",
            "ordinary_timed_p25_p75_seconds": np.quantile(
                timed_seconds, [0.25, 0.75]
            ).tolist(),
            "timed_first_half_over_last_half_median": trend,
            "timing_stable": stable_timing,
            "timing_note": "Measured end-to-end updates include CPU bank preparation. Cold preparation is not attributed to model compute; inspect the separate warmup stage profile. No full run is authorized automatically by these estimates.",
            "last_warmup_stage_profile": {
                name: {
                    "host_call_seconds": sum(
                        row[1] for row in profiles if row[0] == name
                    ),
                    "cuda_stream_seconds": sum(
                        row[2].elapsed_time(row[3]) / 1000
                        for row in profiles
                        if row[0] == name
                    ),
                }
                for name in ("prepare", "forward_backward", "clip_and_optimizer")
            },
            "last_warmup_loader_wait_seconds": profile_loader_wait,
            "profile_note": "Host and CUDA-stream timings overlap and must not be summed; only warmup update5 is instrumented.",
            "training_only_epoch_hours_estimate": train_seconds / 3600
            if stable_timing
            else None,
            "training_only_epoch_cu_estimate": train_seconds / 3600 * cu_per_hour
            if stable_timing
            else None,
            "validation_timing": validation_timing,
            "epoch_plus_two_validations_hours_estimate": (
                train_seconds + 2 * full_validation_estimate
            )
            / 3600
            if stable_timing
            else None,
            "epoch_plus_two_validations_cu_estimate": (
                train_seconds + 2 * full_validation_estimate
            )
            / 3600
            * cu_per_hour
            if stable_timing
            else None,
            "estimate_excludes": [
                "full validation",
                "checkpoint I/O",
                "later batch size distribution",
            ],
            "peak_allocated_gib": peak_allocated / 2**30,
            "peak_reserved_gib": peak_reserved / 2**30,
            "losses": losses,
            "gradient_norms_by_update": gradients,
            "required_route_gradient_maxima": maximum,
            "observed_microbatch_shapes_B_M_H": shapes,
            "train_feed_ids_sha256": hashlib.sha256(
                np.asarray(feed_ids, dtype=np.int32).tobytes()
            ).hexdigest(),
            "validation_timed_feeds": sum(validation_timing["timed_batch_feeds"]),
        }
        if report["modes"]:
            reference = report["modes"]["control"]["train_feed_ids_sha256"]
            if arm["train_feed_ids_sha256"] != reference:
                raise ValueError(
                    "Preflight architectures consumed different training feeds."
                )
        report["modes"][mode] = arm
        persist(ctx, "preflight.json", report)
        print(
            json.dumps(
                {
                    "mode": mode,
                    **{
                        key: arm[key]
                        for key in (
                            "training_only_epoch_hours_estimate",
                            "training_only_epoch_cu_estimate",
                            "peak_allocated_gib",
                        )
                    },
                }
            ),
            flush=True,
        )
        del (
            model,
            trainer,
            optimizer,
            iterator,
            b,
            batch,
            first_batch,
            scores,
            output,
            loss,
            per_feed,
        )
        del taps
        gc.collect()
        torch.cuda.empty_cache()
    report["status"] = "passed"
    report.update(active_mode=None, active_stage="complete")
    costs = [
        report["modes"][mode]["training_only_epoch_cu_estimate"] for mode in TRAIN_MODES
    ]
    report["trainable_arm_one_epoch_cu_estimate"] = (
        sum(costs) if all(cost is not None for cost in costs) else None
    )
    persist(ctx, "preflight.json", report)
    print("Preflight passed. No full training was launched.", flush=True)


def run_preflight(ctx, cu_per_hour):
    try:
        _run_preflight(ctx, cu_per_hour)
    except BaseException as error:
        path = ctx.run / "preflight.json"
        report = (
            json.loads(path.read_text())
            if path.exists()
            else {"identity_sha256": ctx.identity_sha}
        )
        report.update(
            status="failed",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        try:
            persist(ctx, "preflight.json", report)
        except (OSError, ValueError, TypeError) as persistence_error:
            print(
                f"Could not persist failed preflight: {persistence_error}", flush=True
            )
        raise
