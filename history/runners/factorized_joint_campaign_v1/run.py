"""Bounded explicit prepare, CUDA gate, fresh joint train and own-LAST resume."""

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

from common import atomic_json, load_context, persist, tree_sha
from joint_contract import (
    MODE,
    SOURCE,
    admit,
    compare,
    prepare,
    verify_prepared,
    write_cost,
)
from lifecycle import inherited_leases, lock_paths, owned_process


def worker(args):
    inherited_leases(args)
    if args.action == "prepare":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    ctx = load_context(args, gpu=args.action != "prepare")
    if args.action == "prepare":
        prepare(ctx)
        return
    verify_prepared(ctx)
    if args.action == "preflight":
        if any((root / "preflight.json").exists() for root in (ctx.run, ctx.mirror)):
            raise FileExistsError(
                "Preserve the existing gate; no implicit preflight rerun."
            )
        from preflight import run_preflight

        run_preflight(ctx, args.cu_per_hour)
        write_cost(ctx)
        return
    admit(ctx)
    from training import run_training

    persist(
        ctx,
        f"attempts/{args.attempt}.json",
        {
            "action": args.action,
            "preflight_sha256": args.preflight_sha256,
            "explicit_available_cu_after_other_work": args.budget_cu,
            "displayed_cu_per_hour": args.cu_per_hour,
            "wall_minutes": args.wall_minutes,
            "resume_sha256": args.resume_sha256,
            "status": "starting",
        },
    )
    run_training(
        ctx, MODE, resume=args.action == "resume", wall_minutes=args.wall_minutes
    )
    status = json.loads((ctx.run / MODE / "status.json").read_text())
    if status["status"] == "completed_fixed_endpoint":
        compare(ctx)
    persist(
        ctx,
        f"attempts/{args.attempt}.json",
        {
            "action": args.action,
            "status": status["status"],
            "training": status,
            "preflight_sha256": args.preflight_sha256,
            "explicit_available_cu_after_other_work": args.budget_cu,
            "displayed_cu_per_hour": args.cu_per_hour,
            "automatic_resume": False,
        },
    )


def controller(args):
    import fcntl

    root = Path(args.run)
    protected = [
        Path(value).resolve()
        for value in (
            args.source,
            args.reference_source,
            args.reference_run,
            args.reference_mirror,
            args.campaign_run,
            args.campaign_mirror,
            args.data,
            args.cache,
        )
    ]
    for target in (root.resolve(), Path(args.mirror).resolve()):
        if any(
            target == path or target in path.parents or path in target.parents
            for path in protected
        ):
            raise ValueError("Joint outputs must be disjoint from all frozen inputs.")
    args.attempt = uuid.uuid4().hex[:12]
    with ExitStack() as stack:
        descriptors = []
        for path in lock_paths(args):
            handle = stack.enter_context(path.open("a"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            descriptors.append(handle.fileno())
        log = root.parent / f".{root.name}.{args.action}.{args.attempt}.log"
        seconds = (
            600
            if args.action == "prepare"
            else 900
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
            owned_process(command, log, seconds, tuple(descriptors))
            result["status"] = "completed_with_owned_group_cleanup"
        except BaseException as error:
            result["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            result["elapsed_seconds"] = time.monotonic() - started
            # Drive copies stay inside the bounded child; local receipt only here.
            atomic_json(log.with_suffix(".status.json"), result)
            print(json.dumps(result), flush=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "train", "resume"))
    for name in (
        "source",
        "reference-source",
        "reference-run",
        "reference-mirror",
        "campaign-run",
        "campaign-mirror",
        "parent",
        "data",
        "cache",
        "run",
        "mirror",
        "runner-sha256",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--cu-per-hour", type=float)
    parser.add_argument("--budget-cu", type=float)
    parser.add_argument("--wall-minutes", type=float, default=240)
    parser.add_argument("--preflight-sha256")
    parser.add_argument("--resume-sha256")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--attempt", help=argparse.SUPPRESS)
    parser.add_argument("--lease-fds", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.source_sha256 = SOURCE
    training = args.action in {"train", "resume"}
    if not 0 < args.wall_minutes <= 360:
        parser.error("Require wall-minutes within (0,360].")
    if args.action != "prepare" and (
        args.cu_per_hour is None
        or not math.isfinite(args.cu_per_hour)
        or not args.cu_per_hour > 0
    ):
        parser.error("Use the currently displayed positive CU/hour rate.")
    if training and (
        not args.preflight_sha256
        or args.budget_cu is None
        or not 0 < args.budget_cu <= 15
    ):
        parser.error(
            "Training needs explicit reviewed preflight SHA and remaining budget <=15CU."
        )
    if (args.action == "resume") != bool(args.resume_sha256):
        parser.error("Only own-LAST resume accepts and requires a checkpoint SHA.")
    if args.child != bool(args.lease_fds and args.attempt):
        parser.error("Private child requires its inherited leases and attempt.")
    return args


def main():
    args = arguments()
    if tree_sha(Path(__file__).parent) != args.runner_sha256:
        raise ValueError("Frozen joint runner source changed.")
    if args.child:
        worker(args)
        return

    def interrupted(*_):
        raise InterruptedError("Stop only this controller's owned process group.")

    previous = {
        sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        controller(args)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
