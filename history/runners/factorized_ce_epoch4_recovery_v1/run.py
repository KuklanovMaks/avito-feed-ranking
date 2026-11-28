"""Restore selected CE4 LAST, audit no-op resume, then finish its fixed fourth epoch."""

import argparse
import copy
import math
import os
import signal
import subprocess
import sys
import time
import uuid
from contextlib import ExitStack
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

from recovery_contract import (
    CE4_IDENTITY,
    END,
    START,
    bootstrap,
    canonical,
    expected_metadata,
    read,
    recovery_dir,
    restore,
    validate_last,
    verify_recovery,
)


def lock_paths(original):
    root = Path(original.run)
    return (
        root.parent / f".{root.name}.lock",
        Path(original.campaign_run) / ".mature_two_epochs.lock",
        Path(original.campaign_run) / ".night_screen.lock",
        Path(original.reference_run) / ".matched_extension.lock",
    )


def inherited_leases(args, original):
    import fcntl

    descriptors = tuple(map(int, args.lease_fds.split(",")))
    if len(descriptors) != 4 or len(set(descriptors)) != 4:
        raise ValueError("Worker requires all four inherited controller leases.")
    for descriptor, path in zip(descriptors, lock_paths(original)):
        actual, expected = os.fstat(descriptor), path.stat()
        if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError("Inherited lease points to a different lock file.")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return descriptors


def owned_process(command, log, timeout, lease_fds):
    """Allow group-boundary checkpointing; kill only this new owned group if stuck."""
    with log.open("x", encoding="utf-8") as stream:
        child = subprocess.Popen(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=lease_fds,
        )
        try:
            try:
                code = child.wait(timeout=timeout)
            except BaseException:
                if child.poll() is None:
                    os.kill(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        signal_group(child.pid, signal.SIGKILL)
                        child.wait(timeout=15)
                raise
            if code:
                raise RuntimeError(f"Owned recovery process exited {code}; see {log}.")
        finally:
            # A dead worker can leave DataLoader descendants. Keep the shared
            # leases until its owned group is gone on success and every failure.
            cleanup_group(child.pid)


def signal_group(group, sig):
    try:
        os.killpg(group, sig)
    except ProcessLookupError:
        return False
    return True


def wait_group(group, seconds):
    deadline = time.monotonic() + seconds
    while signal_group(group, 0):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def cleanup_group(group):
    if not signal_group(group, signal.SIGTERM):
        return
    if not wait_group(group, 15):
        signal_group(group, signal.SIGKILL)
        if not wait_group(group, 15):
            raise RuntimeError(
                "Owned process group survived bounded cleanup; inspect it before another GPU job."
            )


def no_op(ctx, identity, parent, output, common, resume_sha):
    import torch
    from position_runtime import named_optimizer_state
    from position_trainer import same_rng
    from preflight import shared_summary_eval
    from recovery_trainer import RecoveryTrainer
    from training import SignalTrainer

    from avito_ranker.checkpoint import read_checkpoint, rng_state
    from avito_ranker.config import TrainConfig
    from avito_ranker.features import prepare_batch

    saved = read_checkpoint(parent)
    validate_last(saved, identity, resume_sha, common.sha(parent))
    batch = prepare_batch(next(iter(ctx.loaders["val"])), ctx.stores["val"])
    summaries, results = [], []
    with torch.no_grad():
        for name, cls in (("native", SignalTrainer), ("recovery", RecoveryTrainer)):
            model, _ = common.fresh_model(ctx, "factorized_history")
            extra = (
                {"floor_identity": identity, "resume_sha256": resume_sha}
                if name == "recovery"
                else {}
            )
            trainer = cls(
                model,
                ctx.knots,
                output / name,
                config=TrainConfig(**saved["metadata"]["training"]),
                campaign_sha=ctx.identity_sha,
                **extra,
            )
            trainer.data_signature = copy.deepcopy(saved["metadata"]["data"])
            trainer._resume(parent)
            restored = rng_state()
            if not same_rng(restored, saved["rng"]) or any(
                not torch.equal(v.detach().cpu(), saved["model"][k])
                for k, v in trainer.model.state_dict().items()
            ):
                raise ValueError(
                    "Actual partial checkpoint weights/RNG changed on resume."
                )
            if name == "recovery" and canonical(trainer._metadata()) != canonical(
                saved["metadata"]
            ):
                raise ValueError("Recovery checkpoint recipe changed.")
            trainer.model.eval()
            with (
                shared_summary_eval(model, summaries, replay=name == "recovery"),
                trainer._autocast(),
            ):
                scores = model(batch).float().cpu()
            if not torch.isfinite(scores).all() or not same_rng(restored, rng_state()):
                raise ValueError(
                    "No-op evaluation is nonfinite or consumed training RNG."
                )
            results.append(
                {
                    "scores": scores,
                    "rng": restored,
                    "adam": named_optimizer_state(model, trainer.optimizer),
                    "extensions": trainer.extensions,
                    "cursor": tuple(
                        getattr(trainer, k)
                        for k in ("step", "epoch", "next_group", "seen_feeds")
                    ),
                    "best": (
                        trainer.best_ndcg,
                        trainer.best_step,
                        trainer.best_progress,
                    ),
                }
            )
            del trainer, model
    left, right = results
    if (
        not torch.equal(left["scores"], right["scores"])
        or not same_rng(left["rng"], right["rng"])
        or any(left[k] != right[k] for k in ("adam", "extensions", "cursor", "best"))
    ):
        raise ValueError(
            "Native and recovery resume differ on the actual OWN checkpoint."
        )
    return {
        "status": "passed",
        "original_identity_sha256": CE4_IDENTITY,
        "resume_sha256": resume_sha,
        "updates": 0,
        "weights_named_adam_rng_cursor_best_exact": True,
        "original_metadata_exact": True,
        "shared_summary_eval_exact": True,
        "limitation": "CUDA scatter is controlled in no-grad eval; not a bitwise native GPU training-repeatability claim.",
    }


def worker(args, original, identity, common, base, utility, contract):
    import fcntl

    import torch
    from loss_runtime import GroupCheckedLoader
    from recovery_trainer import RecoveryTrainer
    from training import BoundaryLoader, StopRequested

    from avito_ranker.checkpoint import read_checkpoint
    from avito_ranker.config import TrainConfig

    inherited_leases(args, original)
    root, mirror = Path(args.run), Path(args.mirror)
    recovery = recovery_dir(args)
    prefix = str(recovery.relative_to(root))
    with (root / ".recovery_worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract.verify(original, common, base)
        verify_recovery(args, common, base)
        parent = recovery / "before/ce4/last.pt"
        live = root / "ce4/last.pt"
        if base.matching(live, mirror / "ce4/last.pt", common) != args.resume_sha256:
            raise ValueError(
                "Own LAST advanced after preparation; select its SHA explicitly."
            )
        ctx = utility.context(original, common, identity)
        gate = no_op(
            ctx,
            identity,
            parent,
            recovery / f"noop_{args.attempt}",
            common,
            args.resume_sha256,
        )
        utility.publish(
            args, common, f"{prefix}/attempts/{args.attempt}.noop.json", gate
        )
        saved = read_checkpoint(parent)
        model, _ = common.fresh_model(ctx, "factorized_history")
        trainer = RecoveryTrainer(
            model,
            ctx.knots,
            root / "ce4",
            mirror_dir=mirror / "ce4",
            config=TrainConfig(**saved["metadata"]["training"]),
            campaign_sha=ctx.identity_sha,
            floor_identity=identity,
            resume_sha256=args.resume_sha256,
        )
        del saved
        boundary = BoundaryLoader(
            GroupCheckedLoader(ctx.loaders["train"]),
            trainer,
            time.monotonic() + args.wall_minutes * 60,
        )
        handlers = {
            sig: signal.signal(sig, boundary.request_stop)
            for sig in (signal.SIGINT, signal.SIGTERM)
        }
        started = time.monotonic()
        try:
            utility.publish(
                args,
                common,
                "ce4/status.json",
                {
                    "status": "running",
                    "recovery_attempt": args.attempt,
                    "resume_sha256": args.resume_sha256,
                },
            )
            trainer.fit(
                boundary,
                ctx.stores["train"],
                ctx.loaders["val"],
                ctx.stores["val"],
                resume=parent,
            )
            final = read_checkpoint(live)
            checkpoint_sha = base.matching(live, mirror / "ce4/last.pt", common)
            validate_last(final, identity, checkpoint_sha, checkpoint_sha)
            if final["step"] != END or canonical(final["metadata"]) != canonical(
                expected_metadata(identity)
            ):
                raise ValueError(
                    "Recovered run did not reach the original fixed endpoint."
                )
            if any(
                not torch.equal(v.detach().cpu(), final["model"][k])
                for k, v in trainer.model.state_dict().items()
            ):
                raise ValueError("Completed trainer and LAST weights differ.")
            record = base.endpoint(root / "ce4", END, 4, ctx.identity_sha, common)
            for name in (
                f"validation_step_{END:06d}.json",
                f"validation_step_{END:06d}.npz",
                "recipe.json",
            ):
                base.matching(root / "ce4" / name, mirror / "ce4" / name, common)
            utility.publish(
                args,
                common,
                "ce4/status.json",
                {
                    "status": "completed_fixed_endpoint",
                    "arm": "ce_floor_epoch4",
                    "endpoint": record,
                    "checkpoint_sha256": checkpoint_sha,
                    "elapsed_seconds": time.monotonic() - started,
                    "clipping": base.clipping_summary(
                        root / "ce4/metrics.jsonl", start=START, end=END
                    ),
                    "primary_fixed_LAST_not_inherited_or_selected_best": True,
                    "recovery": {
                        "attempt": args.attempt,
                        "resume_sha256": args.resume_sha256,
                        "provenance": f"{prefix}/identity.json",
                    },
                },
            )
        except BaseException as error:
            utility.publish(
                args,
                common,
                "ce4/status.json",
                {
                    "status": "stopped_at_group_boundary"
                    if isinstance(error, StopRequested)
                    else "failed",
                    "step": trainer.step,
                    "error": f"{type(error).__name__}: {error}",
                    "recovery_attempt": args.attempt,
                    "automatic_retry": False,
                    "resume_policy": "Explicit newly verified OWN LAST SHA; no fresh CE3 restart.",
                },
            )
            raise
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def controller(args, original, identity, common, base, utility, contract):
    import fcntl

    root, mirror = Path(args.run), Path(args.mirror)
    with ExitStack() as stack:
        descriptors = []
        for path in lock_paths(original):
            lock = stack.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            descriptors.append(lock.fileno())
        if args.action == "prepare":
            record = restore(args, identity, common, base, contract, original)
            print(
                canonical({"status": "prepared_no_updates", "recovery": record}),
                flush=True,
            )
            return
        contract.verify(original, common, base)
        record = verify_recovery(args, common, base)
        if record["cursor"]["step"] == END:
            raise ValueError(
                "This checkpoint already reached fixed4; training is unnecessary."
            )
        if (
            base.matching(root / "ce4/last.pt", mirror / "ce4/last.pt", common)
            != args.resume_sha256
        ):
            raise ValueError(
                "OWN LAST changed; prepare an explicit new SHA-bound recovery."
            )
        recovery = recovery_dir(args)
        attempt = uuid.uuid4().hex[:12]
        relative = str(recovery.relative_to(root))
        log = recovery / f"attempts/{attempt}.console.log"
        status = {
            "status": "running_recovery",
            "active": "native_resume",
            "attempt": attempt,
            "resume_sha256": args.resume_sha256,
            "automatic_promotion": False,
        }
        utility.publish(args, common, f"{relative}/attempts/{attempt}.json", status)
        utility.publish(args, common, "status.json", status)
        started = time.monotonic()
        try:
            owned_process(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--child",
                    "--attempt",
                    attempt,
                    "--lease-fds",
                    ",".join(map(str, descriptors)),
                ],
                log,
                (args.wall_minutes + 12) * 60,
                tuple(descriptors),
            )
            bootstrap(args)
            contract.verify(original, common, base)
            verify_recovery(args, common, base)
            base.matching(root / "ce4/status.json", mirror / "ce4/status.json", common)
            if read(root / "ce4/status.json")["status"] != "completed_fixed_endpoint":
                raise ValueError(
                    "Partial recovery cannot be reported as completed epoch4."
                )
            owned_process(
                [
                    sys.executable,
                    str(Path(original.helpers) / "compare_per_feed.py"),
                    str(root / f"parent_snapshot/validation_step_{START:06d}.npz"),
                    str(root / f"ce4/validation_step_{END:06d}.npz"),
                    "--bootstrap",
                    "2000",
                    "--seed",
                    "42",
                    "--output",
                    str(root / "paired_epoch4.json"),
                ],
                recovery / f"attempts/{attempt}.comparison.log",
                180,
                tuple(descriptors),
            )
            common.mirror_file(root / "paired_epoch4.json", root, mirror)
            status.update(
                status="completed_fixed_epoch4",
                active=None,
                comparison=read(root / "paired_epoch4.json"),
                parent_sha256=identity["parent_sha256"],
                recovery_provenance=f"{relative}/identity.json",
            )
        except BaseException as error:
            status.update(
                status="stopped_for_root_review",
                error=f"{type(error).__name__}: {error}",
            )
            raise
        finally:
            elapsed = time.monotonic() - started
            status.update(
                elapsed_seconds=elapsed,
                cu_estimate=elapsed / 3600 * args.cu_per_hour,
                cost_note="This recovery attempt only; supplied rate times wall time, not measured balance.",
            )
            utility.publish(args, common, f"{relative}/attempts/{attempt}.json", status)
            utility.publish(args, common, "status.json", status)
            for path in recovery.glob(f"attempts/{attempt}*.log"):
                common.mirror_file(path, root, mirror)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    for name in ("ce4-source", "runner-sha256", "resume-sha256", "run", "mirror"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--wall-minutes", type=float, default=90)
    parser.add_argument("--cu-per-hour", type=float, required=True)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--attempt", help=argparse.SUPPRESS)
    parser.add_argument("--lease-fds", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if any(
        len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
        for value in (args.runner_sha256, args.resume_sha256)
    ):
        parser.error("Explicit lowercase SHA256 pins are required.")
    if not math.isfinite(args.wall_minutes) or not 1 <= args.wall_minutes <= 120:
        parser.error("Wall minutes must be finite within1..120.")
    if not math.isfinite(args.cu_per_hour) or args.cu_per_hour <= 0:
        parser.error("CU/hour must be finite and positive.")
    if args.child and (
        args.action != "train" or not args.attempt or not args.lease_fds
    ):
        parser.error("Private child requires a train attempt with inherited leases.")
    return args


if __name__ == "__main__":
    args = arguments()
    original, identity, common, base, utility, contract = bootstrap(args)
    if args.child:
        worker(args, original, identity, common, base, utility, contract)
    else:

        def interrupted(*_):
            raise InterruptedError("Stop only this recovery's owned child group.")

        handlers = {
            sig: signal.signal(sig, interrupted)
            for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            controller(args, original, identity, common, base, utility, contract)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
