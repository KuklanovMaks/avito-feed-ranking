"""Disposable real CUDA gates. No tested weights are used for actual continuation."""

import copy
import math
import statistics
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch
from prior_adapter import PARAMETER, inference_model, optimizer_names, trainer_type
from prior_runtime import ELIGIBLE, START, digest, publish


def exact(a, b):
    import numpy as np

    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(exact(x, y) for x, y in zip(a, b))
    return a == b


def named_adam(model, optimizer, common_only=False):
    state = optimizer.state_dict()
    result = []
    for names, group in zip(optimizer_names(model, optimizer), state["param_groups"]):
        result.append(
            {
                "hyperparameters": {k: v for k, v in group.items() if k != "params"},
                "state": {
                    name: {
                        k: v.detach().cpu().clone() if torch.is_tensor(v) else v
                        for k, v in state["state"].get(i, {}).items()
                    }
                    for i, name in names.items()
                    if not (common_only and name == PARAMETER)
                },
            }
        )
    return result


def construct(saved, identity=None, arm=None, device="cuda"):
    from avito_ranker import FeedRanker, ModelConfig, TrainConfig
    from avito_ranker.trainer import _optimizer

    with torch.random.fork_rng(devices=[]):
        if arm is None:
            model = FeedRanker(
                saved["knots"], ModelConfig(**saved["metadata"]["model"])
            )
            model.load_state_dict(saved["model"], strict=True)
        else:
            model = inference_model(
                saved, identity["feature_contract"], identity["runner_sha256"]
            )
    config = TrainConfig(**saved["metadata"]["training"])
    model = model.to(device)
    optimizer = _optimizer(model, config, torch.device(device))
    optimizer.load_state_dict(saved["optimizer"])
    return model, optimizer, config


def native_step(saved, path, group, store, directory, identity=None, device="cuda"):
    """The actual native train loop, with diagnostics/taps and all common Adam/RNG."""
    from training import SignalTrainer

    from avito_ranker.checkpoint import rng_state

    model, _, config = construct(saved, identity, "none" if identity else None, device)
    cls = trainer_type() if identity else SignalTrainer
    extra = (
        {"migrated_metadata": saved["metadata"], "pair_identity": identity}
        if identity
        else {}
    )
    trainer = cls(
        model,
        saved["knots"],
        directory,
        device=device,
        config=config,
        campaign_sha=saved["metadata"]["signal_campaign_sha256"],
        **extra,
    )
    trainer.data_signature = copy.deepcopy(saved["metadata"]["data"])
    trainer._resume(path, extend_to_epochs=4)
    if not exact(rng_state(), saved["rng"]):
        raise ValueError("Native resume did not restore the original RNG.")
    if identity and model.prior_to_head in trainer.optimizer.state:
        raise ValueError("New prior parameter inherited Adam state.")
    trainer.config = replace(
        trainer.config,
        diagnostics_every=1,
        conflict_every=1,
        log_every=1,
        checkpoint_every=10**9,
    )

    class Logger:
        def __init__(self):
            self.values = {}

        def scalars(self, values, step):
            self.values.update(values)

    class Progress:
        def update(self, *args):
            pass

        def set_postfix(self, *args, **kwargs):
            pass

    class Group(list):
        batch_sampler = SimpleNamespace(groups_per_epoch=8953)

    trainer.logger = Logger()
    trainer.model.train()
    taps = []

    def captured(module, positional, keywords, output):
        if keywords.get("return_taps"):
            taps.append(isinstance(output, tuple) and isinstance(output[1], dict))

    handle = model.register_forward_hook(captured, with_kwargs=True)
    try:
        trainer._train_epoch(
            Group(group), store, ELIGIBLE, START + 1, 10**9, None, None, Progress()
        )
    finally:
        handle.remove()
    if (
        not taps
        or not all(taps)
        or (
            identity
            and (
                model.prior_to_head in trainer.optimizer.state
                or model.prior_to_head.count_nonzero()
            )
        )
    ):
        raise ValueError(
            "Native diagnostic path or exact no-op parameter contract failed."
        )
    return {
        "model": {
            n: v.detach().cpu().clone()
            for n, v in model.state_dict().items()
            if n != PARAMETER
        },
        "adam": named_adam(model, trainer.optimizer, common_only=True),
        "rng": rng_state(),
        "cursor": (trainer.step, trainer.seen_feeds, trainer.epoch, trainer.next_group),
        "preclip": float(trainer.logger.values["optimizer/gradient_norm_before_clip"]),
    }


def enrich(group, ctx, signature):
    return [
        {
            **raw,
            "prior5": ctx.builder(raw, ctx.index, "train"),
            "prior5_contract": signature,
        }
        for raw in group
    ]


def update(
    model, optimizer, config, group, store, ctx=None, signature=None, *, observe=True
):
    from avito_ranker.features import prepare_batch
    from avito_ranker.objectives import feed_losses

    model.train()
    optimizer.zero_grad(set_to_none=True)
    if ctx is not None:
        group = enrich(group, ctx, signature)
    consumed = 0
    for raw in group:
        b = prepare_batch(raw, store)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            score = model(b)
            loss = (
                feed_losses(score, b["target"], b["candidate_mask"]).sum()
                / b["group_size"]
            )
        if not torch.isfinite(loss) or score[~b["candidate_mask"]].count_nonzero():
            raise ValueError("Invalid CUDA loss/padded scores.")
        loss.backward()
        consumed += len(b["candidate_mask"])
    if consumed != group[-1]["group_size"] or not group[-1]["group_end"]:
        raise ValueError("Disposable update split a complete native logical group.")
    gradient = (
        None
        if ctx is None or not observe
        else model.prior_to_head.grad.detach().norm(dim=0).cpu().tolist()
    )
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), config.grad_clip, error_if_nonfinite=True
    )
    for params in optimizer.param_groups:
        params["lr"] = config.learning_rate * config.min_lr_ratio
    optimizer.step()
    return gradient


def timing_result(samples):
    if set(samples) != {"outcomes", "native"} or any(
        len(values) != 6 or any(not math.isfinite(v) or v <= 0 for v in values)
        for values in samples.values()
    ):
        raise ValueError("Require six finite positive timing samples per route.")
    ratios = [a / b for a, b in zip(samples["outcomes"], samples["native"])]
    median = statistics.median(ratios)
    mad = statistics.median(abs(r - median) for r in ratios)
    return {
        "seconds": samples,
        "paired_ratios": ratios,
        "median_ratio": median,
        "ratio_mad": mad,
        "review_required": median > 1.10 or median + 2 * mad > 1.10,
        "rule": "Median or median+2MAD above1.10 requests review, not architectural rejection.",
    }


def run(args, identity, ctx):
    from avito_ranker.checkpoint import restore_rng
    from avito_ranker.features import prepare_batch

    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ctx.raw_loaders["train"].batch_sampler.set_epoch(3, 0)
    groups, current = [], []
    for raw in ctx.raw_loaders["train"]:
        current.append(raw)
        if raw["group_end"]:
            groups.append(current)
            current = []
            if len(groups) == 3:
                break
    if len(groups) != 3:
        raise ValueError("Require three complete actual native epoch4 groups.")
    parent = ctx.parent
    payloads = {
        arm: torch.load(
            Path(args.run) / f"initial_{arm}.pt", map_location="cpu", weights_only=False
        )
        for arm in ("none", "outcomes")
    }
    enriched = enrich(groups[0], ctx, identity["feature_contract"])
    prepared = prepare_batch(enriched[0], ctx.stores["train"])
    torch.use_deterministic_algorithms(True)
    original = construct(parent)[0].eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = original(prepared)
        for arm in payloads:
            model = construct(payloads[arm], identity, arm)[0].eval()
            if not torch.equal(model(prepared), expected):
                raise ValueError(
                    f"Controlled actual CUDA initial score mismatch: {arm}"
                )
            del model
    del original
    reference = native_step(
        parent,
        Path(args.run) / "parent_snapshot/last.pt",
        enriched,
        ctx.stores["train"],
        Path(args.run) / "disposable/native",
    )
    control = native_step(
        payloads["none"],
        Path(args.run) / "initial_none.pt",
        enriched,
        ctx.stores["train"],
        Path(args.run) / "disposable/none",
        identity,
    )
    if not exact(reference, control):
        raise ValueError(
            "Actual native CUDA no-op update differs: do not reuse CE4; no automatic fallback."
        )
    del reference, control
    torch.use_deterministic_algorithms(False)
    models = {
        "native": construct(parent),
        "outcomes": construct(payloads["outcomes"], identity, "outcomes"),
    }
    jitter = {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        baseline = models["native"][0].eval()(prepared)
        score = models["outcomes"][0].eval()(prepared)
        jitter = {
            "exact": torch.equal(baseline, score),
            "max_abs": float((baseline - score).abs().max()),
        }
    model, optimizer, config = models["outcomes"]
    if model.prior_to_head in optimizer.state:
        raise ValueError("New prior weights must start with empty Adam state.")
    restore_rng(parent["rng"])
    gradients = []
    for i, group in enumerate(groups):
        gradients.append(
            update(
                model,
                optimizer,
                config,
                group,
                ctx.stores["train"],
                ctx,
                identity["feature_contract"],
            )
        )
        state = optimizer.state[model.prior_to_head]
        if float(state["step"]) != i + 1 or not all(
            state[k].isfinite().all() for k in ("exp_avg", "exp_avg_sq")
        ):
            raise ValueError("Prior Adam state did not begin at its own step1.")
    if (
        not any(value > 0 for value in gradients[0][3:])
        or not model.prior_to_head.count_nonzero()
    ):
        raise ValueError(
            "Actual past-outcome columns have no first-step gradient/update."
        )
    # Independent native model gets the same number of warmup updates.
    for group in groups:
        update(*models["native"], group, ctx.stores["train"])
    samples = {arm: [] for arm in models}
    for repeat in range(6):
        for arm in (
            ("native", "outcomes") if repeat % 2 == 0 else ("outcomes", "native")
        ):
            torch.cuda.synchronize()
            began = time.perf_counter()
            extra = (ctx, identity["feature_contract"]) if arm == "outcomes" else ()
            update(
                *models[arm],
                groups[repeat % 3],
                ctx.stores["train"],
                *extra,
                observe=False,
            )
            torch.cuda.synchronize()
            samples[arm].append(time.perf_counter() - began)
    timing = timing_result(samples)
    result = {
        "status": "needs_throughput_review" if timing["review_required"] else "passed",
        "correctness_passed": True,
        "identity_sha256": digest(identity),
        "controlled_initial_all_arms_exact": True,
        "actual_native_none_model_common_adam_rng_cursor_preclip_exact": True,
        "native_precision_initial": jitter,
        "gradient_norm_by_input_column_first3_steps": gradients,
        "timing": timing,
        "timing_scope": "Three warmup updates per model, six alternating paired samples on the same CUDA stream. Includes actual CPU prior lookup, original preparation, H2D, forward/backward/clip/Adam; raw batches are cached, loader IO/validation/Drive excluded. Two disposable models resident; not an epoch cost forecast.",
        "precision": "Native BF16 outside head, FP32 prior/head; TF32off. Exact checks use disposable deterministic kernels+CUBLAS:4096:8; native training repeatability is not claimed.",
        "tested_weights_reused": False,
        "quality_claim": None,
    }
    publish(args, "cuda_preflight.json", result)
