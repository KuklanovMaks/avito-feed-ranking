"""Reserve matched CE/IDCG continuation. Fresh output only; never launched on import."""

import argparse
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

from lineage import (
    ELIGIBLE,
    END,
    MODES,
    SOURCE_SHA,
    clipping_summary,
    endpoint,
    helpers,
    matching,
    read,
    snapshot,
    validate_parent,
)


def publish(args, common, name, value):
    path = Path(args.run) / name
    common.atomic_json(path, value)
    common.mirror_file(path, Path(args.run), Path(args.mirror))


def execution(args):
    return {k: v for k, v in vars(args).items() if k != "child_arm"}


def verify_snapshot(args, common):
    path = Path(args.run) / "identity.json"
    matching(path, Path(args.mirror) / path.name, common)
    manifest = read(path)
    identity = manifest["identity"]
    if common.canonical_sha(identity) != manifest["identity_sha256"] or identity[
        "execution"
    ] != execution(args):
        raise ValueError("Pair identity or command arguments changed.")
    for relative, digest in identity["snapshots"].items():
        actual = matching(
            Path(args.run) / relative, Path(args.mirror) / relative, common
        )
        if actual != digest:
            raise ValueError(f"Immutable snapshot changed: {relative}")
    return identity


def worker(args, common):
    import fcntl

    import torch
    from common import fresh_model, require_preflight
    from loss_runtime import GroupCheckedLoader, train_scale
    from loss_trainer import LossTrainer
    from training import BoundaryLoader, StopRequested

    from avito_ranker.checkpoint import read_checkpoint
    from avito_ranker.config import TrainConfig

    identity = verify_snapshot(args, common)
    arm = args.child_arm
    run, mirror = Path(args.run) / arm, Path(args.mirror) / arm
    if run.exists() or mirror.exists():
        raise FileExistsError(
            "Arm already exists; no automatic retry or partial-state overwrite."
        )
    with (Path(args.run) / f".{arm}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if run.exists() or mirror.exists():
            raise FileExistsError("Concurrent arm launch detected.")
        context_args = SimpleNamespace(
            **{
                **vars(args),
                "source_sha256": SOURCE_SHA,
                "parent": args.knots_parent,
                "run": args.campaign_run,
                "mirror": args.campaign_mirror,
            }
        )
        ctx = common.load_context(context_args)
        gate = require_preflight(ctx)
        if ctx.identity_sha != identity["campaign_sha256"]:
            raise ValueError(
                "Current data/model context differs from the original campaign."
            )
        if train_scale(ctx.datasets["train"], common.sha) != identity["train_scale"]:
            raise ValueError("The complete train-only weighting population changed.")
        parent = Path(args.run) / "parent_snapshot/last.pt"
        saved = read_checkpoint(parent)
        validate_parent(saved, gate, MODES[args.mode], common.sha(parent))
        config = TrainConfig(**saved["metadata"]["training"])
        del saved
        model, audit = fresh_model(ctx, MODES[args.mode])
        if audit != gate["modes"][MODES[args.mode]]["initialization"]:
            raise ValueError(
                "Fresh model parameter layout differs from original preflight."
            )
        trainer = LossTrainer(
            model,
            ctx.knots,
            run,
            config=config,
            mirror_dir=mirror,
            campaign_sha=ctx.identity_sha,
            loss_identity=identity,
            arm=arm,
        )
        loader = BoundaryLoader(
            GroupCheckedLoader(ctx.loaders["train"]),
            trainer,
            time.monotonic() + args.wall_minutes * 60,
        )
        previous = {
            sig: signal.signal(sig, loader.request_stop)
            for sig in (signal.SIGINT, signal.SIGTERM)
        }
        started, status = time.monotonic(), "running"
        publish(args, common, f"{arm}/status.json", {"status": status, "arm": arm})
        try:
            trainer.fit(
                loader,
                ctx.stores["train"],
                ctx.loaders["val"],
                ctx.stores["val"],
                resume=parent,
                extend_to_epochs=3,
            )
            if (
                trainer.step,
                trainer.seen_feeds,
                trainer.epoch,
                trainer.next_group,
            ) != (END, 3 * ELIGIBLE, 3, 0):
                raise ValueError(
                    "Continuation did not reach the exact epoch3 endpoint."
                )
            record = endpoint(run, END, 3, ctx.identity_sha, common)
            for name in (
                "last.pt",
                f"validation_step_{END:06d}.json",
                f"validation_step_{END:06d}.npz",
            ):
                matching(run / name, mirror / name, common)
            final = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
            if (
                final["step"] != END
                or final["metadata"]["loss_pair"] != trainer._metadata()["loss_pair"]
                or final["metadata"]["training"]["epochs"] != 3
                or not final["optimizer"]["state"]
            ):
                raise ValueError(
                    "Final checkpoint lost its endpoint or loss provenance."
                )
            del final
            status = "completed_fixed_endpoint"
            result = {
                "status": status,
                "arm": arm,
                "endpoint": record,
                "checkpoint_sha256": common.sha(run / "last.pt"),
                "clipping": clipping_summary(run / "metrics.jsonl"),
                "elapsed_seconds": time.monotonic() - started,
                "inherited_best_not_used_for_comparison": True,
            }
            publish(args, common, f"{arm}/status.json", result)
        except BaseException as error:
            status = (
                "stopped_at_group_boundary"
                if isinstance(error, StopRequested)
                else "failed"
            )
            publish(
                args,
                common,
                f"{arm}/status.json",
                {
                    "status": status,
                    "arm": arm,
                    "step": trainer.step,
                    "elapsed_seconds": time.monotonic() - started,
                    "error": f"{type(error).__name__}: {error}",
                    "automatic_retry": False,
                },
            )
            raise
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def owned_process(command, log, timeout_seconds):
    """Only this newly created child group is stopped; no runtime-wide process kill."""
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = process.wait(timeout=timeout_seconds)
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=15)
            raise
        if code:
            raise RuntimeError(
                f"Child exited {code}; inspect {log}. No automatic retry."
            )


def controller(args, common):
    import fcntl

    output, mirror = Path(args.run).resolve(), Path(args.mirror).resolve()
    protected = [
        Path(p).resolve()
        for p in (args.campaign_run, args.campaign_mirror, args.source, args.helpers)
    ]
    if (
        output == mirror
        or any(
            path.is_relative_to(root) for path in (output, mirror) for root in protected
        )
        or not output.parent.is_dir()
        or not mirror.parent.is_dir()
    ):
        raise ValueError(
            "Use separate fresh local/persistent roots with existing parents."
        )
    locks = [
        output.parent / f".{output.name}.lock",
        Path(args.campaign_run) / ".mature_two_epochs.lock",
        Path(args.campaign_run) / ".night_screen.lock",
        Path(args.reference_run) / ".matched_extension.lock",
    ]
    with ExitStack() as stack:
        for path in locks:
            lock = stack.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() or mirror.exists():
            raise FileExistsError(
                "Pair output already exists; preserve partial artifacts for root review."
            )
        output.mkdir()
        mirror.mkdir()
        started = time.monotonic()
        state = {
            "status": "preparing",
            "completed": [],
            "automatic_refit": False,
            "automatic_promotion": False,
            "automatic_retry": False,
        }
        publish(args, common, "status.json", state)
        try:
            identity = snapshot(args, common)
            identity["execution"] = execution(args)
            publish(
                args,
                common,
                "identity.json",
                {
                    "identity": identity,
                    "identity_sha256": common.canonical_sha(identity),
                },
            )
            for arm in ("ce", "idcg_ce"):
                helpers(args)
                verify_snapshot(args, common)
                state.update(status="training", active=arm)
                publish(args, common, "status.json", state)
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--child-arm",
                    arm,
                ]
                owned_process(
                    command,
                    output / f"{arm}.console.log",
                    (args.wall_minutes + 12) * 60,
                )
                result = read(output / arm / "status.json")
                matching(
                    output / arm / "status.json", mirror / arm / "status.json", common
                )
                if result["status"] != "completed_fixed_endpoint":
                    raise RuntimeError(
                        "Partial arm cannot enter the matched comparison."
                    )
                state["completed"].append(arm)
                state[arm] = result
            helpers(args)
            verify_snapshot(args, common)
            command = [
                sys.executable,
                str(Path(args.helpers) / "compare_per_feed.py"),
                str(output / f"ce/validation_step_{END:06d}.npz"),
                str(output / f"idcg_ce/validation_step_{END:06d}.npz"),
                "--bootstrap",
                "2000",
                "--seed",
                "42",
                "--output",
                str(output / "paired_epoch3.json"),
            ]
            owned_process(command, output / "comparison.console.log", 180)
            comparison = read(output / "paired_epoch3.json")
            common.mirror_file(output / "paired_epoch3.json", output, mirror)
            state.update(
                status="completed_fixed_pair", active=None, comparison=comparison
            )
        except BaseException as error:
            state.update(
                status="stopped_for_root_review",
                error=f"{type(error).__name__}: {error}",
            )
            raise
        finally:
            elapsed = time.monotonic() - started
            state.update(
                elapsed_seconds=elapsed,
                billed_runtime_hours=elapsed / 3600,
                cu_estimate=elapsed / 3600 * args.cu_per_hour,
                cost_note="Observed wall time times supplied CU/hour; not an account-balance measurement.",
            )
            publish(args, common, "status.json", state)
            for log in output.glob("*.console.log"):
                common.mirror_file(log, output, mirror)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    for name in (
        "source",
        "helpers",
        "campaign-run",
        "campaign-mirror",
        "reference-source",
        "reference-run",
        "knots-parent",
        "data",
        "cache",
        "run",
        "mirror",
        "parent-sha256",
        "runner-sha256",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--wall-minutes", type=float, default=120)
    parser.add_argument("--cu-per-hour", type=float, required=True)
    parser.add_argument(
        "--child-arm", choices=("ce", "idcg_ce"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if not 0 < args.wall_minutes <= 180 or not 0 < args.cu_per_hour < 100:
        parser.error("Require wall-minutes in (0,180] and a finite current CU/hour.")
    return args


def main():
    args = parse_args()
    common = helpers(args)
    if args.child_arm:
        worker(args, common)
        return

    def interrupted(*_):
        raise InterruptedError(
            "Loss pair interrupted; only owned subprocesses are stopped."
        )

    previous = {
        sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        controller(args, common)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
