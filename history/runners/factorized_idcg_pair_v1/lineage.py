"""Pinned original parents, immutable snapshots, and fixed-endpoint checks."""

import importlib
import json
import math
import sys
from pathlib import Path

SOURCE_SHA = "decf81e4b73e52efe21851111f2c8ab0365023ff2705b01a7d561573e3102bdb"
HELPERS_SHA = "ffb580f7c7129911fd4d48370cb5bbf7e629f70f4be273ebf5fce15b7fac02e0"
START, END, ELIGIBLE, VAL = 17906, 26859, 3151201, 14423
MODES = {"history": "factorized_history", "field": "field_numeric"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def helpers(args):
    import hashlib

    def tree(path):
        digest = hashlib.sha256()
        for file in sorted(Path(path).glob("*.py")):
            digest.update(file.name.encode())
            digest.update(file.read_bytes())
        return digest.hexdigest()

    if (
        tree(Path(args.source) / "avito_ranker") != SOURCE_SHA
        or tree(args.helpers) != HELPERS_SHA
        or tree(Path(__file__).parent) != args.runner_sha256
    ):
        raise ValueError(
            "Source, existing utilities or this runner differ from their pins."
        )
    sys.path[:0] = [str(Path(args.source).resolve()), str(Path(args.helpers).resolve())]
    common = importlib.import_module("common")
    if Path(common.__file__).resolve().parent != Path(args.helpers).resolve():
        raise ImportError("A different campaign common module is imported.")
    return common


def matching(local, mirror, common):
    if (
        not local.is_file()
        or not mirror.is_file()
        or common.sha(local) != common.sha(mirror)
    ):
        raise ValueError(f"Missing or mismatched local/Drive artifact: {local}")
    return common.sha(local)


def endpoint(directory, step, epoch, campaign_sha, common):
    record = read(directory / f"validation_step_{step:06d}.json")
    values = directory / f"validation_step_{step:06d}.npz"
    if (
        record["step"] != step
        or record["epoch"] != epoch
        or record["next_group"] != 0
        or record["seen_feeds"] != epoch * ELIGIBLE
        or record["feeds"] != VAL
        or record["endpoint_kind"] != "full_epoch"
        or record["signal_campaign_sha256"] != campaign_sha
        or record["per_feed_sha256"] != common.sha(values)
    ):
        raise ValueError("Not the complete fixed-epoch endpoint.")
    compare = importlib.import_module("compare_per_feed")
    arrays = compare.load(values, "ndcg_original")
    scores, metric = arrays["ndcg_original"], record["metrics"]["validation/ndcg"]
    if (
        len(arrays["feed_id"]) != VAL
        or not math.isfinite(metric)
        or not -1e-12 <= metric <= 1 + 1e-12
        or ((scores < -1e-12) | (scores > 1 + 1e-12)).any()
        or not math.isclose(
            float(scores.mean(dtype="float64")), metric, rel_tol=0.0, abs_tol=1e-12
        )
    ):
        raise ValueError("Endpoint JSON and per-feed metrics disagree.")
    return record


def validate_parent(saved, gate, mode, parent_sha):
    """Accept only the original campaign's exact epoch2 LAST, never a loss descendant."""
    metadata, identity = saved["metadata"], gate["identity"]
    allowed = {
        "model",
        "training",
        "knots_digest",
        "data",
        "trainable_parameters",
        "torch_version",
        "device",
        "source_digest",
        "extensions",
        "validation_metric",
        "signal_campaign_sha256",
    }
    # The original resume CLI parses --epochs as float and saves 2.0.
    expected_training = {**identity["training"], "epochs": 2.0}
    payload_keys = {
        "model",
        "optimizer",
        "knots",
        "metadata",
        "rng",
        "step",
        "seen_feeds",
        "epoch",
        "next_group",
        "best_ndcg",
        "best_progress",
        "best_step",
        "best_model",
    }
    if (
        set(saved) != payload_keys
        or set(metadata) != allowed
        or saved.get("inference_only")
        or metadata["source_digest"] != SOURCE_SHA
        or metadata["signal_campaign_sha256"] != gate["identity_sha256"]
        or json.dumps(metadata["model"], sort_keys=True)
        != json.dumps(identity["model_configs"][mode], sort_keys=True)
        or json.dumps(metadata["training"], sort_keys=True)
        != json.dumps(expected_training, sort_keys=True)
        or metadata["training"]["schedule_epochs"] != 3
        or saved["step"] != START
        or saved["seen_feeds"] != 2 * ELIGIBLE
        or saved["epoch"] != 2
        or saved["next_group"] != 0
        or not parent_sha
    ):
        raise ValueError(
            "Parent is migrated, incomplete, or not the original epoch2 recipe."
        )
    extension = metadata["extensions"]
    if (
        len(extension) != 1
        or extension[0]["from_step"] != START // 2
        or extension[0]["previous_epochs"] != 1
        or extension[0]["new_epochs"] != 2
        or extension[0]["schedule_epochs"] != 3
    ):
        raise ValueError("Parent training history is not the original1-to2 extension.")
    if (
        not saved.get("optimizer", {}).get("state")
        or not saved["optimizer"].get("param_groups")
        or set(saved.get("rng", {})) != {"python", "numpy", "torch", "cuda"}
    ):
        raise ValueError("Parent lacks resumable AdamW/RNG state.")
    if (
        metadata["data"]["eligible_feeds"] != ELIGIBLE
        or metadata["data"]["sampler"]["indices_digest"]
        != identity["train_indices_sha256"]
        or metadata["knots_digest"] != identity["knots_digest"]
    ):
        raise ValueError("Parent training population or knots changed.")


def snapshot(args, common):
    import torch
    from loss_runtime import train_scale

    from avito_ranker.data import FeedDataset

    mode = MODES[args.mode]
    origin, persistent = Path(args.campaign_run), Path(args.campaign_mirror)
    gate = read(origin / "preflight.json")
    identity = gate["identity"]
    if (
        gate["status"] != "passed"
        or common.canonical_sha(identity) != gate["identity_sha256"]
        or identity["source_sha256"] != SOURCE_SHA
        or identity["runner_sha256"] != HELPERS_SHA
        or identity["groups_per_epoch"] * 2 != START
        or identity["validation_feeds"] != VAL
    ):
        raise ValueError("Original architecture preflight identity is inconsistent.")
    names = (
        "last.pt",
        "status.json",
        "campaign.json",
        "recipe.json",
        "selection.json",
        "validation_step_017906.json",
        "validation_step_017906.npz",
    )
    artifacts = {name: origin / mode / name for name in names}
    artifacts["preflight.json"] = origin / "preflight.json"
    for name, path in artifacts.items():
        peer = persistent / (
            "preflight.json" if name == "preflight.json" else f"{mode}/{name}"
        )
        matching(path, peer, common)
    parent_sha = common.sha(artifacts["last.pt"])
    if parent_sha != args.parent_sha256:
        raise ValueError("The explicitly selected epoch2 checkpoint changed.")
    saved = torch.load(artifacts["last.pt"], map_location="cpu", weights_only=False)
    validate_parent(saved, gate, mode, parent_sha)
    record = endpoint(origin / mode, START, 2, gate["identity_sha256"], common)
    status, campaign = read(artifacts["status.json"]), read(artifacts["campaign.json"])
    if (
        status["status"] != "completed_fixed_endpoint"
        or status["fixed_endpoint"] != record
        or status["last_checkpoint_sha256"] != parent_sha
        or status["mode"] != mode
        or campaign["identity"] != identity
        or campaign["identity_sha256"] != gate["identity_sha256"]
    ):
        raise ValueError("Parent completion or campaign report is inconsistent.")
    if common.canonical_sha(read(artifacts["recipe.json"])) != common.canonical_sha(
        saved["metadata"]
    ):
        raise ValueError("Parent recipe report differs from checkpoint metadata.")
    dataset = FeedDataset([Path(args.cache) / "train"])
    if (
        common.sha(Path(args.cache) / "train/manifest.json")
        != identity["cache_manifests"]["train"]
        or [m["fingerprint"] for m in dataset.manifests]
        != saved["metadata"]["data"]["train"]
    ):
        raise ValueError("Weight calibration is not the parent's training split.")
    scale = train_scale(dataset, common.sha)
    if scale["eligible"] != ELIGIBLE or not math.isclose(
        scale["scale"], 0.8834557980370926, rel_tol=1e-12
    ):
        raise ValueError(
            "Train-only weighting population differs from the reviewed counts."
        )
    result = {
        "schema": "factorized-idcg-pair-v1",
        "mode": mode,
        "parent_sha256": parent_sha,
        "parent_metadata": saved["metadata"],
        "campaign_sha256": gate["identity_sha256"],
        "source_sha256": SOURCE_SHA,
        "helpers_sha256": HELPERS_SHA,
        "runner_sha256": args.runner_sha256,
        "train_scale": scale,
        "start_step": START,
        "end_step": END,
        "arms": ["ce", "idcg_ce"],
        "objective_sha256": common.sha(Path(__file__).with_name("loss_runtime.py")),
        "snapshots": {},
    }
    del saved
    output, mirror = Path(args.run), Path(args.mirror)
    for name, source in artifacts.items():
        common.mirror_file(source, source.parent, output / "parent_snapshot")
        copied = output / "parent_snapshot" / name
        common.mirror_file(copied, output, mirror)
        result["snapshots"][str(copied.relative_to(output))] = matching(
            copied, mirror / copied.relative_to(output), common
        )
    for name, root in (
        ("source/avito_ranker", Path(args.source) / "avito_ranker"),
        ("helpers", Path(args.helpers)),
        ("runner", Path(__file__).parent),
    ):
        for source in sorted(root.glob("*.py")):
            common.mirror_file(source, root, output / "parent_snapshot" / name)
            copied = output / "parent_snapshot" / name / source.name
            common.mirror_file(copied, output, mirror)
            result["snapshots"][str(copied.relative_to(output))] = matching(
                copied, mirror / copied.relative_to(output), common
            )
    return result


def clipping_summary(path, start=START, end=END, interval=250):
    rows = [
        read_row
        for line in path.read_text().splitlines()
        if (read_row := json.loads(line))
        and start < read_row["step"] <= end
        and "optimizer/gradient_norm_before_clip" in read_row
    ]
    if [r["step"] for r in rows] != list(
        range((start // interval + 1) * interval, end + 1, interval)
    ):
        raise ValueError("Missing or duplicate measured clipping diagnostics.")
    norms = [r["optimizer/gradient_norm_before_clip"] for r in rows]
    multipliers = [r["optimizer/clip_multiplier"] for r in rows]
    if not all(math.isfinite(n) and n >= 0 for n in norms) or not all(
        math.isfinite(m) and 0 < m <= 1 for m in multipliers
    ):
        raise ValueError("Invalid observed gradient norm.")
    return {
        "measurement_steps": [r["step"] for r in rows],
        "denominator": len(rows),
        "sampled_clip_rate": sum(m < 1 for m in multipliers) / len(rows),
        "mean_preclip_norm": sum(norms) / len(rows),
        "max_preclip_norm": max(norms),
        "mean_clip_multiplier": sum(multipliers) / len(rows),
        "scope": "Existing diagnostic steps only, not every optimizer update.",
    }
