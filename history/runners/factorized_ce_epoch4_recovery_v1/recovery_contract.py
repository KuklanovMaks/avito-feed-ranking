"""Recover an explicitly selected OWN CE4 LAST; preserve the original experiment."""

import copy
import hashlib
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

CE4_SOURCE = "45e64fe9a2a3f687fdea929ea53b06c6535f7517c15971c36c45ee7ca7d65d4a"
CE4_IDENTITY = "b486c5357ec8b7ea8ae28f44d8458e140b3ea8ff4e0619dcea2f23d099fdb98b"
START, END, GROUPS, ELIGIBLE = 26859, 35812, 8953, 3151201


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical(value):
    return json.dumps(value, sort_keys=True)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def tree_sha(path):
    value = hashlib.sha256()
    for file in sorted(Path(path).glob("*.py")):
        value.update(file.name.encode())
        value.update(file.read_bytes())
    return value.hexdigest()


def expected_metadata(identity):
    before = copy.deepcopy(identity["parent_metadata"])
    before["training"]["epochs"] = 4
    floor = before["training"]["learning_rate"] * before["training"]["min_lr_ratio"]
    before["extensions"].append(
        {
            "from_step": START,
            "previous_epochs": 3,
            "new_epochs": 4,
            "schedule_epochs": 3.0,
            "lr_after_schedule": floor,
        }
    )
    before["ce_floor_extension"] = {
        "identity": copy.deepcopy(identity),
        "start_step": START,
        "end_step": END,
        "objective": "original native ordinary CE; no runtime override",
        "schedule_epochs": 3.0,
        "floor_lr": floor,
        "inherited_best_may_precede_phase": True,
        "primary_result": "LAST at fixed step 35812, not selected best",
    }
    return before


def validate_last(saved, identity, expected_sha, actual_sha):
    """Require exact frozen recipe and a committed optimizer-group boundary."""
    step, epoch, cursor, seen = (
        saved[k] for k in ("step", "epoch", "next_group", "seen_feeds")
    )
    logical = identity["parent_metadata"]["training"]["logical_batch"]
    if (
        expected_sha != actual_sha
        or saved.get("inference_only")
        or canonical(saved["metadata"]) != canonical(expected_metadata(identity))
        or any(type(v) is not int for v in (step, epoch, cursor, seen))
        or not START < step <= END
        or not 0 <= cursor < GROUPS
        or step != epoch * GROUPS + cursor
        or seen != epoch * ELIGIBLE + min(cursor * logical, ELIGIBLE)
        or len(saved["optimizer"]["param_groups"]) != 2
        or not saved["optimizer"]["state"]
        or set(saved["rng"]) != {"python", "numpy", "torch", "cuda"}
        or saved["best_model"] is None
        or not isinstance(saved["best_step"], int)
        or not 0 < saved["best_step"] <= step
    ):
        raise ValueError("Not the selected OWN CE4 LAST/Adam/RNG/committed cursor.")


def bootstrap(args):
    if tree_sha(Path(__file__).parent) != args.runner_sha256:
        raise ValueError("Recovery source differs from its reviewed pin.")
    if tree_sha(args.ce4_source) != CE4_SOURCE:
        raise ValueError("Frozen original CE4 source changed.")
    record = read(Path(args.mirror) / "identity.json")
    identity = record["identity"]
    if digest(identity) != CE4_IDENTITY or record["identity_sha256"] != CE4_IDENTITY:
        raise ValueError("Recovery is limited to the originally launched CE4 identity.")
    original = SimpleNamespace(
        **identity["execution"], action="train", child_stage=None
    )
    if (
        original.run != args.run
        or original.mirror != args.mirror
        or original.runner_sha256 != CE4_SOURCE
    ):
        raise ValueError("Original run paths/source must be preserved exactly.")
    sys.path.insert(0, str(Path(args.ce4_source).resolve()))
    spec = importlib.util.spec_from_file_location(
        "contract", Path(args.ce4_source) / "contract.py"
    )
    contract = importlib.util.module_from_spec(spec)
    sys.modules["contract"] = contract
    spec.loader.exec_module(contract)
    common, base, utility = contract.libraries(original)
    return original, identity, common, base, utility, contract


def copy_missing(source, target):
    """Never silently replace conflicting local data after a runtime recovery."""
    source, target = Path(source), Path(target)
    if target.exists():
        if sha(source) != sha(target):
            raise ValueError(f"Existing local/Drive artifact differs: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".recovering")
    shutil.copy2(source, temporary)
    if sha(temporary) != sha(source):
        raise OSError(f"Recovery copy checksum mismatch: {source}")
    os.replace(temporary, target)


def recovery_dir(args):
    return Path(args.run) / "recovery" / args.resume_sha256[:16]


def committed_metrics(path, step, interval=250):
    """Catch an incomplete mirror before spending GPU time; native logger trims tails."""
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise ValueError("Corrupt complete metrics row.") from None
                break
            if type(row.get("step")) is not int:
                raise ValueError("Invalid metrics step.")
            if (
                START < row["step"] <= step
                and "optimizer/gradient_norm_before_clip" in row
            ):
                rows.append(row)
    expected = list(range((START // interval + 1) * interval, step + 1, interval))
    if [r["step"] for r in rows] != expected:
        raise ValueError(
            "Committed clipping history is missing or duplicated; recover logs before training."
        )
    for row in rows:
        norm = row["optimizer/gradient_norm_before_clip"]
        multiplier = row["optimizer/clip_multiplier"]
        if (
            not math.isfinite(norm)
            or norm < 0
            or not math.isfinite(multiplier)
            or not 0 < multiplier <= 1
        ):
            raise ValueError("Invalid committed gradient diagnostic.")
    return {"diagnostic_steps": expected, "committed_through_step": step}


def restore(args, identity, common, base, contract, original):
    """Restore historical artifacts before LAST, then snapshot everything overwritten."""
    import torch

    root, mirror = Path(args.run), Path(args.mirror)
    if not mirror.is_dir() or not mirror.parent.is_dir():
        raise FileNotFoundError(
            "Real persistent run required; never fabricate a Drive mount."
        )
    if root.is_relative_to(mirror) or mirror.is_relative_to(root):
        raise ValueError("Local run and persistent mirror must be disjoint.")
    root.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in mirror.rglob("*") if p.is_file())
    files.sort(key=lambda p: p == mirror / "ce4/last.pt")
    for source in files:
        # A prior recovery may be resumed only as a new SHA-bound attempt; its
        # immutable provenance is copied too. Transient locks are not artifacts.
        if source.name.startswith(".") or source.name.endswith((".tmp", ".recovering")):
            continue
        copy_missing(source, root / source.relative_to(mirror))
    contract.verify(original, common, base)
    gate = read(root / "noop_preflight.json")
    if gate.get("status") != "passed" or gate.get("identity_sha256") != CE4_IDENTITY:
        raise ValueError("Original actual-parent no-op gate is missing or changed.")
    path = root / "ce4/last.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    validate_last(
        saved,
        identity,
        args.resume_sha256,
        base.matching(path, mirror / "ce4/last.pt", common),
    )
    if canonical(read(root / "ce4/recipe.json")) != canonical(saved["metadata"]):
        raise ValueError("Existing recipe does not describe the selected checkpoint.")
    metrics = committed_metrics(root / "ce4/metrics.jsonl", saved["step"])
    recovery = recovery_dir(args)
    record_path = recovery / "identity.json"
    record = {
        "schema": "factorized-ce4-own-last-recovery-v1",
        "original_identity_sha256": CE4_IDENTITY,
        "original_runner_sha256": CE4_SOURCE,
        "recovery_runner_sha256": args.runner_sha256,
        "resume_sha256": args.resume_sha256,
        "cursor": {k: saved[k] for k in ("step", "epoch", "next_group", "seen_feeds")},
        "end_step": END,
        "original_metadata_preserved": True,
        "schedule_epochs": 3.0,
        "committed_metrics": metrics,
        "snapshots": {},
    }
    del saved
    if record_path.exists():
        existing = read(record_path)
        if {k: v for k, v in existing.items() if k != "snapshots"} != {
            k: v for k, v in record.items() if k != "snapshots"
        }:
            raise ValueError("Prepared recovery identity changed.")
        verify_recovery(args, common, base)
        return existing
    selected = [root / "status.json", root / "ce4/status.json"]
    selected += [p for p in (root / "ce4").iterdir() if p.is_file()]
    for source in sorted(set(selected)):
        if not source.exists() or source.name.startswith("."):
            continue
        relative = source.relative_to(root)
        target = recovery / "before" / relative
        copy_missing(source, target)
        common.mirror_file(target, root, mirror)
        record["snapshots"][str(target.relative_to(root))] = sha(target)
    common.atomic_json(record_path, record)
    common.mirror_file(record_path, root, mirror)
    return record


def verify_recovery(args, common, base):
    root, mirror = Path(args.run), Path(args.mirror)
    path = recovery_dir(args) / "identity.json"
    base.matching(path, mirror / path.relative_to(root), common)
    record = read(path)
    if (
        record["original_identity_sha256"] != CE4_IDENTITY
        or record["original_runner_sha256"] != CE4_SOURCE
        or record["recovery_runner_sha256"] != args.runner_sha256
        or record["resume_sha256"] != args.resume_sha256
    ):
        raise ValueError("Recovery lineage differs from explicitly selected OWN LAST.")
    for relative, expected in record["snapshots"].items():
        if base.matching(root / relative, mirror / relative, common) != expected:
            raise ValueError(f"Recovery snapshot changed: {relative}")
    return record
