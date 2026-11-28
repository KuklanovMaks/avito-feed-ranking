"""Immutable controls, actual resource admission and strict own-LAST recovery."""

import math
from pathlib import Path

from mono_common import (
    CONTROLS,
    ELIGIBLE,
    END,
    GROUPS,
    MODE,
    MODEL_FACTORY,
    NATIVE,
    VAL,
    canonical_sha,
    fresh_model,
    load_file,
    matched,
    mirror_file,
    persist,
    read,
    sha,
)


def prepare(ctx):
    if any((r / "identity.json").exists() for r in (ctx.run, ctx.mirror)):
        raise FileExistsError("Preparation already exists; preserve it.")
    for epoch, source in ctx.controls.items():
        for suffix in (".json", ".npz"):
            name = f"controls/global512_epoch{epoch}" + suffix
            target = ctx.run / name
            if target.exists() or (ctx.mirror / name).exists():
                raise FileExistsError("Control snapshot already exists.")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.with_suffix(suffix).read_bytes())
            mirror_file(target, ctx.run, ctx.mirror)
    baseline = Path(ctx.args.baseline_run)
    for source, relative in (
        (baseline / "identity.json", "controls/baseline_identity.json"),
        (baseline / MODE / "status.json", "controls/baseline_status.json"),
    ):
        target = ctx.run / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or (ctx.mirror / relative).exists():
            raise FileExistsError("Baseline provenance snapshot already exists.")
        target.write_bytes(source.read_bytes())
        mirror_file(target, ctx.run, ctx.mirror)
    model, initialization = fresh_model(ctx)
    del model
    persist(ctx, "initialization.json", initialization)
    persist(
        ctx,
        "identity.json",
        {"identity": ctx.identity, "identity_sha256": ctx.identity_sha},
    )
    print(
        "[prepare] Fresh prefix-intent512, train-only knots and completed global512 epoch2/3 controls verified.",
        flush=True,
    )


def verify_prepared(ctx):
    names = [
        "identity.json",
        "initialization.json",
        "controls/baseline_identity.json",
        "controls/baseline_status.json",
    ]
    names += [
        f"controls/global512_epoch{epoch}{suffix}"
        for epoch in CONTROLS
        for suffix in (".json", ".npz")
    ]
    for relative in names:
        local, remote = ctx.run / relative, ctx.mirror / relative
        if not local.exists() and remote.is_file():
            mirror_file(remote, ctx.mirror, ctx.run)
        if local.exists():
            matched(local, ctx.run, ctx.mirror)
    identity = read(ctx.run / "identity.json")
    if (
        identity["identity_sha256"] != ctx.identity_sha
        or canonical_sha(identity["identity"]) != ctx.identity_sha
    ):
        raise ValueError("Prepared architecture, data, sources or recipe changed.")
    for epoch, stem in ctx.controls.items():
        for suffix in (".json", ".npz"):
            if sha(ctx.run / f"controls/global512_epoch{epoch}{suffix}") != sha(
                stem.with_suffix(suffix)
            ):
                raise ValueError("Immutable control snapshot changed.")
    pins = ctx.identity["baseline_d512"]["artifact_sha256"]
    for relative, key in (
        ("controls/baseline_identity.json", "identity.json"),
        ("controls/baseline_status.json", f"{MODE}/status.json"),
    ):
        if sha(ctx.run / relative) != pins[key]:
            raise ValueError("Immutable global512 provenance snapshot changed.")


def refuse_terminal(ctx):
    for root in (ctx.run, ctx.mirror):
        if (root / "paired_epoch3.json").exists() or any(
            (root / MODE / f"validation_step_{END:06d}.{suffix}").exists()
            for suffix in ("json", "npz")
        ):
            raise ValueError(
                "Final endpoint exists; inspect artifacts instead of replaying training."
            )


def validate_own_last(ctx, saved, checkpoint_sha):
    meta = saved["metadata"]
    step, epoch, group, seen = (
        saved[k] for k in ("step", "epoch", "next_group", "seen_feeds")
    )
    if (
        saved.get("inference_only")
        or checkpoint_sha != ctx.args.resume_sha256
        or not 0 < step < END
        or step != epoch * GROUPS + group
        or not 0 <= group < GROUPS
        or seen != epoch * ELIGIBLE + group * ctx.config.logical_batch
        or meta["source_digest"] != NATIVE
        or meta["mono_campaign_sha256"] != ctx.identity_sha
        or meta["model_source_sha256"] != ctx.identity["model_source_sha256"]
        or meta["runner_source_sha256"] != ctx.identity["runner_sha256"]
        or meta["model_factory"] != MODEL_FACTORY
        or canonical_sha(meta["model"]) != canonical_sha(ctx.identity["model"])
        or canonical_sha(meta["training"]) != canonical_sha(ctx.config.to_dict())
        or meta["knots_digest"] != ctx.identity["knots_digest"]
        or meta["extensions"] != []
        or not saved["optimizer"]["state"]
        or not meta["optimizer_parameter_names"]
        or set(saved["rng"]) != {"python", "numpy", "torch", "cuda"}
    ):
        raise ValueError("Resume requires this standalone recipe's own partial LAST.")


def restore_own_last(ctx):
    import shutil

    from avito_ranker.checkpoint import read_checkpoint

    refuse_terminal(ctx)
    local, remote = ctx.run / MODE, ctx.mirror / MODE
    if not (remote / "last.pt").is_file():
        raise FileNotFoundError("A persistent own LAST is required.")
    files = sorted(
        p
        for p in remote.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and not p.name.endswith((".tmp", ".copying"))
    )
    files.sort(key=lambda p: p.name == "last.pt")
    for source in files:
        if not (ctx.run / source.relative_to(ctx.mirror)).exists():
            mirror_file(source, ctx.mirror, ctx.run)
    checkpoint = local / "last.pt"
    digest = matched(checkpoint, ctx.run, ctx.mirror)
    saved = read_checkpoint(checkpoint)
    validate_own_last(ctx, saved, digest)
    histories = []
    for root in (local, remote):
        if canonical_sha(read(root / "recipe.json")) != canonical_sha(
            saved["metadata"]
        ):
            raise ValueError("Own-LAST recipe differs from metadata.")
        rows = []
        with (root / "metrics.jsonl").open(encoding="utf-8") as stream:
            import json

            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n") or stream.read():
                        raise ValueError("Corrupt committed metric history.") from None
                    break
                if row["step"] <= saved["step"]:
                    rows.append(row)
        histories.append(canonical_sha(rows))
    if histories[0] != histories[1]:
        raise ValueError("Committed local and Drive logs differ.")
    manifest = {}
    for label, root in (("local", local), ("drive", remote)):
        for source in sorted(root.rglob("*")):
            if (
                not source.is_file()
                or source.name.startswith(".")
                or source.name.endswith((".tmp", ".copying"))
            ):
                continue
            relative = (
                Path("attempts")
                / ctx.args.attempt
                / "before"
                / label
                / source.relative_to(root)
            )
            target = ctx.run / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            if sha(target) != sha(source):
                raise OSError("Preserved pre-resume artifact changed.")
            mirror_file(target, ctx.run, ctx.mirror)
            manifest[relative.as_posix()] = matched(target, ctx.run, ctx.mirror)
    persist(
        ctx,
        f"attempts/{ctx.args.attempt}/before_manifest.json",
        {
            "identity_sha256": ctx.identity_sha,
            "last_sha256": digest,
            "cursor": [saved[k] for k in ("step", "epoch", "next_group", "seen_feeds")],
            "files": manifest,
        },
    )
    return checkpoint


def validation_steps():
    return sorted(set(range(4477, END + 1, 4477)) | {GROUPS, 2 * GROUPS, END})


def write_cost(ctx, gate):
    timed = gate["ordinary_groups"]
    minutes = None
    if timed["timing_stable"]:
        seconds = (
            END * timed["mean_seconds"]
            + len(validation_steps()) * gate["validation_seconds_measured"]
        )
        minutes = seconds / 60 * 1.25 + 15
    persist(
        ctx,
        "cost.json",
        {
            "identity_sha256": ctx.identity_sha,
            "preflight_sha256": sha(ctx.run / "preflight.json"),
            "conservative_minutes_estimate": minutes,
            "peak_reserved_fraction": gate["peak_reserved_bytes"]
            / gate["total_memory_bytes"],
            "fixed_steps": END,
            "fixed_seen_feeds": 3 * ELIGIBLE,
            "validation_steps": validation_steps(),
            "training_admitted": False,
            "limits": "Twenty-four complete logical groups after forty warmup groups, plus eight times one measured full-validation duration;25% allowance and15min IO. This extrapolates eight future validation passes from one actual full pass. Full logical352 maximum-shape stress with resident Adam gates memory, not a full-run speed guarantee. V3 tracks CU consumption only; an explicit operational emergency wall is independent of CU.",
        },
    )


def admit(ctx, gate):
    import torch
    from mono_common import require_preflight

    verified = require_preflight(ctx)
    if canonical_sha(verified) != canonical_sha(gate):
        raise ValueError("Own width gate changed during admission.")
    cost_path = ctx.run / "cost.json"
    if not cost_path.exists():
        mirror_file(ctx.mirror / "cost.json", ctx.mirror, ctx.run)
    matched(cost_path, ctx.run, ctx.mirror)
    cost, args = read(cost_path), ctx.args
    forecast = cost["conservative_minutes_estimate"]
    if (
        gate["gpu"] != torch.cuda.get_device_name(0)
        or gate["total_memory_bytes"]
        != torch.cuda.get_device_properties(0).total_memory
        or args.preflight_sha256 != sha(ctx.run / "preflight.json")
        or cost["preflight_sha256"] != args.preflight_sha256
        or cost["identity_sha256"] != ctx.identity_sha
        or forecast is None
        or not math.isfinite(forecast)
        or cost["peak_reserved_fraction"] >= 0.85
        or not gate["maximum_shape_training_stress"]["passed"]
        or not gate["maximum_shape_training_stress"]["resident_adam_before_stress"]
        or gate["maximum_shape_training_stress"]["logical_group_feeds"]
        != ctx.config.logical_batch
        or gate["maximum_shape_training_stress"]["shape_B_M_H"]
        != [ctx.config.micro_batch, 300, 256]
        or not gate["mask_checks"]["passed"]
        or not gate["prefix_checks"]["passed"]
        or not gate["prefix_checks"]["actual_cuda_execution"]
        or not gate["prefix_checks"]["global_aux_recomputed_from_raw"]
        or gate["prefix_checks"]["tail_gradient_nonzero"] != 0
        or gate["prefix_checks"]["global_aux_negative_control_delta"] <= 1e-5
        or not gate["required_route_gradient_maxima"]
        or (args.action == "train" and forecast > args.wall_minutes)
    ):
        raise ValueError(
            "Standalone correctness or operational emergency-wall admission failed."
        )


def compare(ctx, epoch):
    import numpy as np

    if epoch not in CONTROLS:
        raise ValueError("Only predeclared fixed epochs2 and3 are compared.")
    helper = load_file(
        "mono_comparison_helper", Path(ctx.args.helpers) / "compare_per_feed.py"
    )
    target = ctx.run / MODE / f"validation_step_{epoch * GROUPS:06d}.npz"
    record = read(target.with_suffix(".json"))
    for path in (target, target.with_suffix(".json")):
        matched(path, ctx.run, ctx.mirror)
    if (
        record["mono_campaign_sha256"] != ctx.identity_sha
        or record["per_feed_sha256"] != sha(target)
        or tuple(
            record[k] for k in ("step", "epoch", "next_group", "seen_feeds", "feeds")
        )
        != (epoch * GROUPS, epoch, 0, epoch * ELIGIBLE, VAL)
    ):
        raise ValueError("Standalone endpoint provenance/cursor differs.")
    reference = ctx.run / f"controls/global512_epoch{epoch}.npz"
    a, b = helper.load(reference, "ndcg_original"), helper.load(target, "ndcg_original")
    for key in (
        "feed_id",
        "user_id",
        "timestamp",
        "candidate_count",
        "positive_count",
        "history_length",
        "missing_user",
    ):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(
                "Completed global512 and intent512 validation feeds are not aligned."
            )
    report_path = ctx.run / f"paired_epoch{epoch}.json"
    if report_path.exists():
        saved = read(report_path)
        if saved["identity_sha256"] != ctx.identity_sha or saved["endpoint_sha256"][
            "mono"
        ] != sha(target):
            raise ValueError(
                "An existing paired report belongs to a different endpoint."
            )
        matched(report_path, ctx.run, ctx.mirror)
        return saved
    x, y = (r["ndcg_original"].astype(np.float64) for r in (a, b))
    if abs(float(y.mean()) - record["metrics"]["validation/ndcg"]) > 1e-12:
        raise ValueError("Validation endpoint JSON/NPZ metrics differ.")
    clusters, interval = helper.cluster_interval(y - x, b["user_id"], 2000, 42)
    report = {
        "identity_sha256": ctx.identity_sha,
        "step": epoch * GROUPS,
        "endpoint_role": "primary" if epoch == 3 else "predeclared_intermediate",
        "intent_minus_global512": {
            **helper.summary(x, y, np.ones(VAL, dtype=bool)),
            "clusters": clusters,
            "paired_user_ci95": interval,
        },
        "descriptive_segments": helper.segments(b, x, y),
        "endpoint_sha256": {"global512": sha(reference), "mono": sha(target)},
        "interpretation": "Fresh prefix-intent trial at matched fixed2/3epoch exposure, width512/heads8/FFN2048, loss/logical352/micro64/schedule. History prefix mask and prefix-local observable-address repeat change together; all global numeric/summary paths remain. Matched initialized tensors do not imply stochastic trajectory parity. CI excludes training-seed and adaptive validation-selection uncertainty. No automatic promotion, refit, extension or submission.",
    }
    persist(ctx, f"paired_epoch{epoch}.json", report)
    print(
        f"[comparison] epoch={epoch} role={report['endpoint_role']} intent512={float(y.mean()):.9f} global512={float(x.mean()):.9f} delta={float((y - x).mean()):+.9f} CI={interval}",
        flush=True,
    )
    return report
