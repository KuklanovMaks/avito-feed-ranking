"""One fresh two-epoch factorial cell, pinned to the completed C/H/F evidence."""

import json
import math
from dataclasses import replace
from pathlib import Path

import common

SOURCE = "36d562d1c49c10b6f9a4a261dc733440b7f8009b03cfc8f5ba3cf32a71e6f215"
BASE = "decf81e4b73e52efe21851111f2c8ab0365023ff2705b01a7d561573e3102bdb"
HELPERS = "ffb580f7c7129911fd4d48370cb5bbf7e629f70f4be273ebf5fce15b7fac02e0"
SIGNAL = "f4cbbc4792da39bc1d516de833eeecf8a13bb25a5e91c37f0a80a9fc3690ab76"
END, ELIGIBLE, GROUPS, VAL = 17906, 3151201, 8953, 14423
MODE = "factorized_joint"
ENDPOINTS = {
    "C": ("late_compact", 0.37246222399196294),
    "H": ("factorized_history", 0.37951265125406825),
    "F": ("field_numeric", 0.3726271318323056),
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def matched_file(path, local_root, mirror_root):
    peer = Path(mirror_root) / Path(path).relative_to(local_root)
    if common.sha(path) != common.sha(peer):
        raise ValueError(f"Reference local/Drive mismatch: {path}")
    return common.sha(path)


def bind_original_controls(ctx):
    """Validate old identities before changing only the joint stopping duration."""
    import numpy as np
    from compare_per_feed import load

    args, identity = ctx.args, ctx.identity
    if args.source_sha256 != SOURCE or identity["groups_per_epoch"] != GROUPS:
        raise ValueError("Unexpected joint source or native epoch size.")
    if (
        len(ctx.datasets["train"].eligible) != ELIGIBLE
        or len(ctx.datasets["val"]) != VAL
    ):
        raise ValueError("Joint requires the exact original development population.")
    origin = Path(args.campaign_run)
    gate_path = origin / "preflight.json"
    gate_sha = matched_file(gate_path, origin, args.campaign_mirror)
    gate = read(gate_path)
    expected = dict(identity, source_sha256=BASE, runner_sha256=HELPERS)
    expected["model_configs"] = {
        k: v for k, v in identity["model_configs"].items() if k != MODE
    }
    if (
        gate["status"] != "passed"
        or gate["identity_sha256"] != SIGNAL
        or common.canonical_sha(gate["identity"]) != SIGNAL
        or common.canonical_sha(expected) != SIGNAL
        or set(gate["modes"]) != {"control", "factorized_history", "field_numeric"}
    ):
        raise ValueError(
            "The original C/H/F campaign identity or fresh recipe differs."
        )
    controls, arrays, files = {}, {}, {}
    for label, (mode, expected_ndcg) in ENDPOINTS.items():
        root = Path(args.reference_run if label == "C" else args.campaign_run)
        mirror = args.reference_mirror if label == "C" else args.campaign_mirror
        stem = root / mode / "validation_step_017906"
        record = read(stem.with_suffix(".json"))
        values = stem.with_suffix(".npz")
        endpoint_sha = matched_file(stem.with_suffix(".json"), root, mirror)
        values_sha = matched_file(values, root, mirror)
        campaign_key = (
            "routing_campaign_sha256" if label == "C" else "signal_campaign_sha256"
        )
        campaign_sha = common.REFERENCE_CAMPAIGN_SHA if label == "C" else SIGNAL
        if (
            tuple(
                record[k]
                for k in ("step", "epoch", "next_group", "seen_feeds", "feeds")
            )
            != (END, 2, 0, 2 * ELIGIBLE, VAL)
            or record["endpoint_kind"] != "full_epoch"
            or record[campaign_key] != campaign_sha
            or record["per_feed_sha256"] != values_sha
            or not math.isclose(
                record["metrics"]["validation/ndcg"],
                expected_ndcg,
                abs_tol=1e-12,
                rel_tol=0,
            )
        ):
            raise ValueError(f"{label} is not the verified original epoch2 endpoint.")
        arrays[label] = load(values, "ndcg_original")
        if len(arrays[label]["feed_id"]) != VAL or not math.isclose(
            float(arrays[label]["ndcg_original"].mean(dtype=np.float64)),
            expected_ndcg,
            abs_tol=1e-12,
            rel_tol=0,
        ):
            raise ValueError(f"{label} per-feed metrics disagree with the endpoint.")
        if label != "C":
            campaign = read(root / mode / "epoch1_snapshot/campaign.json")
            matched_file(root / mode / "epoch1_snapshot/campaign.json", root, mirror)
            if (
                campaign["identity_sha256"] != SIGNAL
                or common.canonical_sha(campaign["identity"]) != SIGNAL
                or campaign["initialization"] != gate["modes"][mode]["initialization"]
                or campaign["initialization"]["trained_weights_loaded"] is not False
            ):
                raise ValueError(f"{label} was not the original fresh initialization.")
        for suffix in (".json", ".npz"):
            files[f"controls/{label}{suffix}"] = stem.with_suffix(suffix)
        controls[label] = {
            "mode": mode,
            "step": END,
            "ndcg": expected_ndcg,
            "campaign_sha256": campaign_sha,
            "endpoint_sha256": endpoint_sha,
            "per_feed_sha256": values_sha,
        }
    for label in ("H", "F"):
        for key in (
            "feed_id",
            "user_id",
            "timestamp",
            "candidate_count",
            "positive_count",
            "history_length",
            "missing_user",
        ):
            if not np.array_equal(arrays["C"][key], arrays[label][key]):
                raise ValueError(f"Factorial controls differ in aligned {key}.")
    ctx.config = replace(ctx.config, epochs=2.0)
    identity.update(
        schema="fresh-factorized-joint-campaign-v1",
        training=ctx.config.to_dict(),
        original_signal_campaign_sha256=SIGNAL,
        original_signal_preflight_sha256=gate_sha,
        original_initializations={
            mode: gate["modes"][mode]["initialization"]
            for mode in ("factorized_history", "field_numeric")
        },
        fixed_epoch2_controls=controls,
        execution_paths={
            name: str(Path(getattr(args, name)).resolve())
            for name in (
                "source",
                "parent",
                "data",
                "cache",
                "run",
                "mirror",
                "reference_run",
                "campaign_run",
            )
        },
        training_kind="fresh matched random components; original train-only knots; no trained weights",
    )
    ctx.identity_sha = common.canonical_sha(identity)
    ctx.control_files = files
    return ctx


def prepare(ctx):
    if (ctx.run / "identity.json").exists() or (ctx.mirror / "identity.json").exists():
        raise FileExistsError("Joint preparation already exists; never replace it.")
    for relative, source in ctx.control_files.items():
        target = ctx.run / relative
        if target.exists() or (ctx.mirror / relative).exists():
            raise FileExistsError(
                f"Joint immutable snapshot already exists: {relative}"
            )
        common.mirror_file(source, source.parent, target.parent)
        copied = target.parent / source.name
        copied.rename(target)
        common.mirror_file(target, ctx.run, ctx.mirror)
    common.persist(
        ctx,
        "identity.json",
        {"identity": ctx.identity, "identity_sha256": ctx.identity_sha},
    )


def verify_prepared(ctx):
    path = ctx.run / "identity.json"
    if not path.exists():
        # Only recover this runner's tiny immutable records; no model or index rebuild.
        for relative in [
            *ctx.control_files,
            "identity.json",
            "preflight.json",
            "cost.json",
        ]:
            peer = ctx.mirror / relative
            local = ctx.run / relative
            if peer.is_file():
                if local.exists() and common.sha(local) != common.sha(peer):
                    raise ValueError(f"Conflicting prepared artifact: {relative}")
                if not local.exists():
                    common.mirror_file(peer, ctx.mirror, ctx.run)
    for relative in ("identity.json", *ctx.control_files):
        matched_file(ctx.run / relative, ctx.run, ctx.mirror)
    record = read(path)
    if (
        record["identity_sha256"] != ctx.identity_sha
        or common.canonical_sha(record["identity"]) != ctx.identity_sha
    ):
        raise ValueError("Joint source, controls or recipe changed after preparation.")
    for relative, origin in ctx.control_files.items():
        if common.sha(ctx.run / relative) != common.sha(origin):
            raise ValueError("Frozen comparison snapshot changed.")


def validate_own_last(ctx, saved, checkpoint_sha):
    meta = saved["metadata"]
    step, epoch, group, seen = (
        saved[k] for k in ("step", "epoch", "next_group", "seen_feeds")
    )
    if (
        checkpoint_sha != ctx.args.resume_sha256
        or saved.get("inference_only")
        or not 0 < step < END
        or step != epoch * GROUPS + group
        or not 0 <= group < GROUPS
        or seen != epoch * ELIGIBLE + group * ctx.config.logical_batch
        or meta["source_digest"] != SOURCE
        or meta["signal_campaign_sha256"] != ctx.identity_sha
        or common.canonical_sha(meta["model"])
        != common.canonical_sha(vars(ctx.model_configs[MODE]))
        or common.canonical_sha(meta["training"])
        != common.canonical_sha(ctx.config.to_dict())
        or meta["knots_digest"] != ctx.identity["knots_digest"]
        or meta["extensions"] != []
        or not saved["optimizer"]["state"]
        or set(saved["rng"]) != {"python", "numpy", "torch", "cuda"}
    ):
        raise ValueError(
            "Resume requires this joint recipe's explicitly selected partial LAST."
        )


def refuse_terminal(ctx):
    for root in (ctx.run, ctx.mirror):
        if (root / "paired_epoch2.json").exists() or any(
            (root / MODE / f"validation_step_{END:06d}.{suffix}").exists()
            for suffix in ("json", "npz")
        ):
            raise ValueError(
                "Fixed endpoint artifacts already exist; inspect completion, never replay it."
            )


def restore_own_last(ctx):
    """Fill missing local files, then preserve both variants before native rewind."""
    import shutil

    from avito_ranker.checkpoint import read_checkpoint

    refuse_terminal(ctx)
    local, remote = ctx.run / MODE, ctx.mirror / MODE
    if not (remote / "last.pt").is_file():
        raise FileNotFoundError(
            "Own resume requires the persistent LAST as well as local LAST."
        )
    files = sorted(
        p
        for p in remote.rglob("*")
        if p.is_file()
        and not p.name.startswith(".")
        and not p.name.endswith((".tmp", ".copying"))
    )
    files.sort(key=lambda path: path.name == "last.pt")
    for source in files:
        target = ctx.run / source.relative_to(ctx.mirror)
        if not target.exists():
            common.mirror_file(source, ctx.mirror, ctx.run)
    checkpoint = local / "last.pt"
    checkpoint_sha = matched_file(checkpoint, ctx.run, ctx.mirror)
    saved = read_checkpoint(checkpoint)
    validate_own_last(ctx, saved, checkpoint_sha)
    committed = []
    for directory in (local, remote):
        if common.canonical_sha(
            read(directory / "recipe.json")
        ) != common.canonical_sha(saved["metadata"]):
            raise ValueError("Own-LAST local/Drive recipe differs from its metadata.")
        rows = []
        with (directory / "metrics.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    if line.endswith("\n") or stream.read():
                        raise ValueError("Corrupt committed metrics history.") from None
                    break
                if row["step"] <= saved["step"]:
                    rows.append(row)
        committed.append(common.canonical_sha(rows))
    if committed[0] != committed[1]:
        raise ValueError(
            "Local/Drive committed history differs; restore it explicitly."
        )
    manifest = {}
    for label, directory in (("local", local), ("drive", remote)):
        for source in sorted(directory.rglob("*")):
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
                / source.relative_to(directory)
            )
            target = ctx.run / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)
            if common.sha(source) != common.sha(target):
                raise OSError("Own-LAST preservation snapshot changed.")
            common.mirror_file(target, ctx.run, ctx.mirror)
            manifest[relative.as_posix()] = matched_file(target, ctx.run, ctx.mirror)
    common.persist(
        ctx,
        f"attempts/{ctx.args.attempt}/before_manifest.json",
        {
            "identity_sha256": ctx.identity_sha,
            "resume_sha256": checkpoint_sha,
            "cursor": [saved[k] for k in ("step", "epoch", "next_group", "seen_feeds")],
            "files": manifest,
            "local_copy_policy": "Only absent files filled from Drive; existing local variants preserved.",
        },
    )
    return checkpoint, saved


def validate_device(gate):
    import torch

    if (
        torch.cuda.get_device_name(0) != gate["gpu"]
        or torch.cuda.get_device_properties(0).total_memory
        != gate["total_memory_bytes"]
    ):
        raise ValueError(
            "Current GPU differs from the measured joint preflight; no stale admission."
        )


def write_cost(ctx):
    gate = common.require_preflight(ctx)
    row = gate["modes"][MODE]
    if row["timing_stable"]:
        # Exact native cadence:4477,8953,8954,13431,17906 = five full passes.
        seconds = 2 * row["training_only_epoch_hours_estimate"] * 3600
        seconds += 5 * row["validation_timing"]["full_validation_seconds_extrapolated"]
        conservative_minutes = seconds / 60 * 1.25 + 12
    else:
        conservative_minutes = None
    peak_fraction = row["peak_reserved_gib"] * 2**30 / gate["total_memory_bytes"]
    result = {
        "identity_sha256": ctx.identity_sha,
        "preflight_sha256": common.sha(ctx.run / "preflight.json"),
        "fixed_updates": END,
        "fixed_seen_feeds": 2 * ELIGIBLE,
        "five_validation_passes": True,
        "conservative_minutes_estimate": conservative_minutes,
        "measured_peak_reserved_fraction": peak_fraction,
        "training_admitted": False,
        "limits": "Mean8 early groups plus5 extrapolated val passes;25% allowance+12min I/O. Not a worst-case guarantee or billing measurement. Root supplies remaining CU after context/preflight. Unstable timing or memory>=85% blocks admission; no retry or batch change.",
    }
    common.persist(ctx, "cost.json", result)


def admit(ctx):
    gate = common.require_preflight(ctx)
    validate_device(gate)
    cost = read(ctx.run / "cost.json")
    matched_file(ctx.run / "preflight.json", ctx.run, ctx.mirror)
    matched_file(ctx.run / "cost.json", ctx.run, ctx.mirror)
    args = ctx.args
    if (
        cost["identity_sha256"] != ctx.identity_sha
        or cost["preflight_sha256"] != common.sha(ctx.run / "preflight.json")
        or args.preflight_sha256 != cost["preflight_sha256"]
        or cost["conservative_minutes_estimate"] is None
        or cost["measured_peak_reserved_fraction"] >= 0.85
        or not all(
            row["required_route_gradient_maxima"] for row in gate["modes"].values()
        )
        or args.cu_per_hour * (args.wall_minutes + 20) / 60 > args.budget_cu
        or (
            args.action == "train"
            and cost["conservative_minutes_estimate"] > args.wall_minutes
        )
    ):
        raise ValueError(
            "Joint correctness/cost/root budget admission failed; no training."
        )


def compare(ctx):
    import numpy as np
    from compare_per_feed import cluster_interval, load, segments, summary

    target = ctx.run / MODE / f"validation_step_{END:06d}.npz"
    record = read(target.with_suffix(".json"))
    if record["signal_campaign_sha256"] != ctx.identity_sha or record[
        "per_feed_sha256"
    ] != common.sha(target):
        raise ValueError("Joint fixed endpoint identity differs.")
    rows = {
        label: load(ctx.run / f"controls/{label}.npz", "ndcg_original")
        for label in ENDPOINTS
    }
    rows["J"] = load(target, "ndcg_original")
    for row in rows.values():
        for key in (
            "feed_id",
            "user_id",
            "timestamp",
            "candidate_count",
            "positive_count",
            "history_length",
            "missing_user",
        ):
            if not np.array_equal(rows["J"][key], row[key]):
                raise ValueError("Joint and factorial controls do not align.")
    values = {key: row["ndcg_original"].astype(np.float64) for key, row in rows.items()}
    report = {
        "identity_sha256": ctx.identity_sha,
        "step": END,
        "feeds": VAL,
        "comparisons": {},
    }
    for label in ("H", "C", "F"):
        delta = values["J"] - values[label]
        clusters, interval = cluster_interval(delta, rows["J"]["user_id"], 2000, 42)
        report["comparisons"][f"J_minus_{label}"] = {
            **summary(values[label], values["J"], np.ones(VAL, dtype=bool)),
            "paired_user_ci95": interval,
            "clusters": clusters,
        }
    interaction = values["J"] - values["H"] - values["F"] + values["C"]
    report["factorial_interaction"] = {
        "formula": "(J-H)-(F-C)",
        "mean": float(interaction.mean()),
        "paired_user_ci95": cluster_interval(
            interaction, rows["J"]["user_id"], 2000, 42
        )[1],
    }
    report["descriptive_segments_J_minus_H"] = segments(
        rows["J"], values["H"], values["J"]
    )
    report["endpoint_sha256"] = {
        label: common.sha(ctx.run / f"controls/{label}.npz") for label in ENDPOINTS
    }
    report["endpoint_sha256"]["J"] = common.sha(target)
    report["interpretation"] = (
        "Primary J-H at exact epoch2. Interaction is conditional on these four single-seed fits and reused validation, not causal proof or seed uncertainty. Never compare this endpoint to selected BEST3.5 as an isolated architecture effect. No automatic promotion/refit."
    )
    common.persist(ctx, "paired_epoch2.json", report)
