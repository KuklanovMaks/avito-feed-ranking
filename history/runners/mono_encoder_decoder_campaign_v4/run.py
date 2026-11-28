"""Separate prefix-intent512 arm: prepare / own CUDA gate / train / own-LAST."""

import argparse
import json
import math
import os
import signal
import sys
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

# Unique local module names; helper modules are always imported by exact path.
from mono_common import (
    HELPERS,
    atomic_json,
    load_context,
    load_file,
    persist,
    require_preflight,
    tree_sha,
)
from mono_contract import admit, prepare, verify_prepared


def lifecycle(args):
    if tree_sha(args.helpers) != HELPERS:
        raise ValueError("Frozen lifecycle/helper source changed.")
    return load_file("mono_owned_lifecycle", Path(args.helpers) / "lifecycle.py")


def worker(args):
    lifecycle(args).inherited_leases(args)
    cpu_only = args.action == "prepare"
    if cpu_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ctx = load_context(args, gpu=not cpu_only)
    if args.action == "prepare":
        prepare(ctx)
        return
    verify_prepared(ctx)
    if args.action == "preflight":
        from mono_preflight import run_preflight

        if any((root / "preflight.json").exists() for root in (ctx.run, ctx.mirror)):
            raise FileExistsError(
                "Preserve the previous gate; no automatic retest or gate adoption."
            )
        run_preflight(ctx)
        return
    gate = require_preflight(ctx)
    admit(ctx, gate)
    from mono_training import run_training

    persist(
        ctx,
        f"attempts/{args.attempt}.json",
        {
            "action": args.action,
            "status": "starting",
            "preflight_sha256": args.preflight_sha256,
            "compute_units_policy": "monitor_only_no_stop_threshold",
            "displayed_cu_per_hour": args.cu_per_hour,
            "wall_minutes": args.wall_minutes,
            "resume_sha256": args.resume_sha256,
        },
    )
    result = run_training(ctx, gate)
    persist(
        ctx,
        f"attempts/{args.attempt}.json",
        {
            "action": args.action,
            "status": result["status"],
            "training": result,
            "preflight_sha256": args.preflight_sha256,
            "automatic_resume": False,
            "compute_units_policy": "monitor_only_no_stop_threshold",
        },
    )


def controller(args):
    import fcntl

    root, remote = Path(args.run).resolve(), Path(args.mirror).resolve()
    protected = [
        Path(getattr(args, name)).resolve()
        for name in (
            "source",
            "model_source",
            "model_config",
            "helpers",
            "parent",
            "campaign_run",
            "campaign_mirror",
            "reference_run",
            "baseline_run",
            "baseline_mirror",
            "data",
            "cache",
        )
    ]
    protected.append(Path(__file__).resolve().parent)
    for target in (root, remote):
        if any(
            target == p or target in p.parents or p in target.parents for p in protected
        ):
            raise ValueError("Mono outputs must be disjoint from frozen inputs.")
    if root == remote or root in remote.parents or remote in root.parents:
        raise ValueError("Local and persistent output trees must be distinct.")
    root.parent.mkdir(parents=True, exist_ok=True)
    args.attempt = uuid.uuid4().hex[:12]
    owned = lifecycle(args)
    with ExitStack() as stack:
        descriptors = []
        for path in owned.lock_paths(args):
            handle = stack.enter_context(path.open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            descriptors.append(handle.fileno())
        log = root.parent / f".{root.name}.{args.action}.{args.attempt}.log"
        seconds = (
            600
            if args.action == "prepare"
            else 1200
            if args.action == "preflight"
            else (args.wall_minutes + 12) * 60
        )
        command = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            *sys.argv[1:],
            "--child",
            "--attempt",
            args.attempt,
            "--lease-fds",
            ",".join(map(str, descriptors)),
        ]
        started = time.monotonic()
        result = {
            "action": args.action,
            "attempt": args.attempt,
            "status": "failed_or_interrupted",
            "console": str(log),
        }
        try:
            owned.owned_process(command, log, seconds, tuple(descriptors))
            result["status"] = "completed_with_owned_group_cleanup"
        except BaseException as error:
            result["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            result["elapsed_seconds"] = time.monotonic() - started
            atomic_json(log.with_suffix(".status.json"), result)
            print(json.dumps(result), flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "train", "resume"))
    for name in (
        "source",
        "model-source",
        "model-sha256",
        "model-config",
        "model-config-sha256",
        "helpers",
        "parent",
        "campaign-run",
        "campaign-mirror",
        "reference-run",
        "baseline-run",
        "baseline-mirror",
        "baseline-identity-sha256",
        "baseline-epoch2-npz-sha256",
        "baseline-epoch3-npz-sha256",
        "data",
        "cache",
        "run",
        "mirror",
        "runner-sha256",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--cu-per-hour", type=float)
    parser.add_argument("--wall-minutes", type=float)
    parser.add_argument("--preflight-sha256")
    parser.add_argument("--resume-sha256")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--attempt", help=argparse.SUPPRESS)
    parser.add_argument("--lease-fds", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.action in {"train", "resume"} and (
        args.wall_minutes is None
        or not math.isfinite(args.wall_minutes)
        or args.wall_minutes <= 0
    ):
        parser.error(
            "Set an explicit positive operational emergency wall, not a CU allocation."
        )
    if args.cu_per_hour is not None and (
        not math.isfinite(args.cu_per_hour) or args.cu_per_hour <= 0
    ):
        parser.error("An optional reported CU/hour rate must be finite and positive.")
    if args.action in {"train", "resume"} and not args.preflight_sha256:
        parser.error(
            "Training requires this intent512 source/config identity's actual CUDA gate SHA."
        )
    if (args.action == "resume") != bool(args.resume_sha256):
        parser.error("Only own-LAST recovery accepts and requires a checkpoint SHA.")
    if args.child != bool(args.lease_fds and args.attempt):
        parser.error("Private worker needs its inherited leases.")
    return args


def main():
    args = arguments()
    if tree_sha(Path(__file__).parent) != args.runner_sha256:
        raise ValueError("Frozen mono runner changed.")
    if args.child:
        worker(args)
        return

    def interrupted(*_):
        raise InterruptedError("Stop only this controller's owned process group.")

    previous = {
        s: signal.signal(s, interrupted) for s in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        controller(args)
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


if __name__ == "__main__":
    main()
