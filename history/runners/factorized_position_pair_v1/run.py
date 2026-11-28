"""Explicit prepare, CUDA parity and bounded train actions for one position reserve."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"

from provenance import (
    ELIGIBLE,
    END,
    LOSS_UTILS_SHA,
    MODE,
    SOURCE_SHA,
    cuda_gate,
    libraries,
    read,
    snapshot,
    verify_snapshot,
)


def publish(args, common, name, value):
    path = Path(args.run) / name
    common.atomic_json(path, value)
    common.mirror_file(path, Path(args.run), Path(args.mirror))


def execution(args):
    return {
        key: value
        for key, value in vars(args).items()
        if key not in ("action", "child_stage")
    }


def context(args, common, identity):
    ctx = common.load_context(
        SimpleNamespace(
            **{
                **vars(args),
                "source_sha256": SOURCE_SHA,
                "parent": args.knots_parent,
                "run": args.campaign_run,
                "mirror": args.campaign_mirror,
            }
        )
    )
    common.require_preflight(ctx)
    if ctx.identity_sha != identity["campaign_sha256"]:
        raise ValueError(
            "Live context differs from the immutable original history campaign."
        )
    return ctx


def control_reference(args, identity, common, base):
    """Reuse only the verified ordinary CE arm from the pinned IDCG protocol."""
    import torch

    root, mirror = Path(args.ce_run), Path(args.ce_mirror)
    base.matching(root / "identity.json", mirror / "identity.json", common)
    record = read(root / "identity.json")
    control = record["identity"]
    if common.canonical_sha(control) != record["identity_sha256"]:
        raise ValueError("Reused CE identity is invalid.")
    for key in (
        "parent_sha256",
        "parent_metadata",
        "source_sha256",
        "helpers_sha256",
        "campaign_sha256",
    ):
        if control[key] != identity[key]:
            raise ValueError(f"Reused CE protocol differs: {key}")
    if (
        control["runner_sha256"] != LOSS_UTILS_SHA
        or control["mode"] != MODE
        or control["start_step"] != 17906
        or control["end_step"] != END
    ):
        raise ValueError("Reused control is not the pinned ordinary CE continuation.")
    arm, peer = root / "ce", mirror / "ce"
    for name in (
        "last.pt",
        "status.json",
        f"validation_step_{END:06d}.json",
        f"validation_step_{END:06d}.npz",
    ):
        base.matching(arm / name, peer / name, common)
    endpoint = base.endpoint(arm, END, 3, identity["campaign_sha256"], common)
    status = read(arm / "status.json")
    if status["status"] != "completed_fixed_endpoint" or status["endpoint"] != endpoint:
        raise ValueError("Reused CE is not a complete matching endpoint.")
    saved = torch.load(arm / "last.pt", map_location="cpu", weights_only=False)
    meta = saved["metadata"]
    expected_training = {**identity["parent_metadata"]["training"], "epochs": 3}
    loss = meta.get("loss_pair", {})
    if (
        (saved["step"], saved["epoch"], saved["next_group"], saved["seen_feeds"])
        != (END, 3, 0, 3 * ELIGIBLE)
        or loss.get("arm") != "ce"
        or loss.get("effective_training_objective") != "ce"
        or loss.get("identity") != control
        or len(saved["optimizer"]["param_groups"]) != 2
        or json.dumps(meta["training"], sort_keys=True)
        != json.dumps(expected_training, sort_keys=True)
        or any(
            common.canonical_sha(meta[key])
            != common.canonical_sha(identity["parent_metadata"][key])
            for key in (
                "data",
                "model",
                "knots_digest",
                "torch_version",
                "source_digest",
            )
        )
    ):
        raise ValueError(
            "Reused CE checkpoint has different objective/state/stream/schedule metadata."
        )
    return {
        "directory": str(arm),
        "endpoint": endpoint,
        "identity_sha256": record["identity_sha256"],
        "checkpoint_sha256": common.sha(arm / "last.pt"),
        "per_feed_sha256": common.sha(arm / f"validation_step_{END:06d}.npz"),
        "limitation": "Same protocol and controlled-kernel equivalence; native CUDA scatter-add remains nondeterministic in both arms.",
    }


def worker(args, common, base):
    import fcntl

    with (Path(args.run) / f".{args.child_stage}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return worker_body(args, common, base)


def worker_body(args, common, base):
    import numpy as np
    import torch
    from checks_and_export import cuda_control_parity, export_relevance
    from loss_runtime import GroupCheckedLoader
    from position_data import position_loader
    from position_trainer import PositionTrainer
    from train_audit import audit_indices, train_audit
    from training import BoundaryLoader, StopRequested

    from avito_ranker.checkpoint import read_checkpoint
    from avito_ranker.config import TrainConfig

    identity = verify_snapshot(args, common, base)
    if identity["execution"] != execution(args):
        raise ValueError("Reserve command identity changed.")
    if args.child_stage == "parity":
        if (
            args.action != "preflight"
            or (Path(args.run) / "cuda_parity_artifacts").exists()
            or (Path(args.run) / "cuda_preflight.json").exists()
        ):
            raise ValueError("Parity is a fresh, explicit preflight action only.")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    else:
        if (
            args.action != "train"
            or not (Path(args.run) / "training_started.json").exists()
        ):
            raise ValueError(
                "Training child requires the explicit controller launch record."
            )
        cuda_gate(args, identity, common, base)
        if torch.are_deterministic_algorithms_enabled():
            raise ValueError(
                "Production position training must keep the original determinism policy."
            )
    ctx = context(args, common, identity)
    parent = Path(args.run) / "parent_snapshot/last.pt"
    sidecar = Path(args.sidecar) / "positions.int16.bin"
    if args.child_stage == "parity":
        result = cuda_control_parity(
            ctx, identity, parent, Path(args.run) / "cuda_parity_artifacts", sidecar
        )
        publish(args, common, "cuda_preflight.json", result)
        return
    arm = args.child_stage
    run, mirror = Path(args.run) / arm, Path(args.mirror) / arm
    if run.exists() or mirror.exists():
        raise FileExistsError(
            "Arm artifacts already exist; partial resume is explicitly unsupported."
        )
    saved = read_checkpoint(parent)
    base.validate_parent(
        saved,
        read(Path(args.run) / "parent_snapshot/preflight.json"),
        MODE,
        common.sha(parent),
    )
    config = TrainConfig(**saved["metadata"]["training"])
    model, _ = common.fresh_model(ctx, MODE)
    model.load_state_dict(saved["model"], strict=True)
    del saved
    trainer = PositionTrainer(
        model,
        ctx.knots,
        run,
        config=config,
        mirror_dir=mirror,
        campaign_sha=ctx.identity_sha,
        position_identity=identity,
        arm=arm,
    )
    side_loader = position_loader(ctx.loaders["train"], sidecar)
    boundary = BoundaryLoader(
        GroupCheckedLoader(side_loader),
        trainer,
        time.monotonic() + args.wall_minutes * 60,
    )
    previous = {
        sig: signal.signal(sig, boundary.request_stop)
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    started = time.monotonic()
    publish(args, common, f"{arm}/status.json", {"status": "running", "arm": arm})
    try:
        indices = audit_indices(ctx.datasets["train"])
        np.save(run / "train_audit_indices.npy", indices)
        common.mirror_file(
            run / "train_audit_indices.npy", Path(args.run), Path(args.mirror)
        )
        initial, _ = train_audit(
            trainer,
            ctx.datasets["train"],
            ctx.stores["train"],
            sidecar,
            run / "train_audit_parent",
            indices,
        )
        trainer.fit(
            boundary,
            ctx.stores["train"],
            ctx.loaders["val"],
            ctx.stores["val"],
            resume=parent,
            extend_to_epochs=3,
        )
        if (trainer.step, trainer.epoch, trainer.next_group, trainer.seen_feeds) != (
            END,
            3,
            0,
            3 * ELIGIBLE,
        ):
            raise ValueError(
                "Position continuation did not reach the exact full epoch3 endpoint."
            )
        endpoint = base.endpoint(run, END, 3, ctx.identity_sha, common)
        for name in (
            "last.pt",
            f"validation_step_{END:06d}.json",
            f"validation_step_{END:06d}.npz",
        ):
            base.matching(run / name, mirror / name, common)
        final, batch = train_audit(
            trainer,
            ctx.datasets["train"],
            ctx.stores["train"],
            sidecar,
            run / "train_audit_endpoint",
            indices,
            run / "train_audit_parent/scores.npz",
        )
        exported = export_relevance(trainer, batch)
        for audit in ("train_audit_parent", "train_audit_endpoint"):
            for file in (run / audit).iterdir():
                common.mirror_file(file, Path(args.run), Path(args.mirror))
        publish(
            args,
            common,
            f"{arm}/status.json",
            {
                "status": "completed_fixed_endpoint",
                "arm": arm,
                "endpoint": endpoint,
                "last_checkpoint_sha256": common.sha(run / "last.pt"),
                "train_audit_parent": initial,
                "train_audit_endpoint": final,
                "relevance_export": exported,
                "clipping": base.clipping_summary(run / "metrics.jsonl"),
                "elapsed_seconds": time.monotonic() - started,
            },
        )
    except BaseException as error:
        publish(
            args,
            common,
            f"{arm}/status.json",
            {
                "status": "paused_at_boundary"
                if isinstance(error, StopRequested)
                else "failed",
                "step": trainer.step,
                "error": f"{type(error).__name__}: {error}",
                "automatic_retry": False,
                "elapsed_seconds": time.monotonic() - started,
            },
        )
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def owned_process(command, log, timeout):
    with log.open("x", encoding="utf-8") as stream:
        child = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            code = child.wait(timeout=timeout)
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=180)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait(timeout=15)
            raise
        if code:
            raise RuntimeError(
                f"Child exited {code}; inspect {log}. No automatic retry."
            )


def controller(args, common, base):
    import fcntl

    output, mirror = Path(args.run).resolve(), Path(args.mirror).resolve()
    protected = [
        Path(p).resolve()
        for p in (
            args.campaign_run,
            args.campaign_mirror,
            args.source,
            args.helpers,
            args.loss_utils,
            args.sidecar,
            args.sidecar_mirror,
        )
    ]
    if (
        output.is_relative_to(mirror)
        or mirror.is_relative_to(output)
        or any(
            path.is_relative_to(root) for path in (output, mirror) for root in protected
        )
    ):
        raise ValueError(
            "Use separate reserve roots outside all protected source/artifact directories."
        )
    with ExitStack() as stack:
        for path in (
            output.parent / f".{output.name}.lock",
            Path(args.campaign_run) / ".mature_two_epochs.lock",
            Path(args.campaign_run) / ".night_screen.lock",
            Path(args.reference_run) / ".matched_extension.lock",
        ):
            lock = stack.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "prepare":
            if output.exists() or mirror.exists():
                raise FileExistsError(
                    "Reserve outputs exist; do not overwrite a previous or partial snapshot."
                )
            output.mkdir()
            mirror.mkdir()
            identity = snapshot(args, common, base)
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
            publish(
                args,
                common,
                "status.json",
                {"status": "prepared_no_training", "automatic_launch": False},
            )
            return
        identity = verify_snapshot(args, common, base)
        if identity["execution"] != execution(args):
            raise ValueError("Reserve execution parameters changed after preparation.")
        if args.action == "preflight":
            if (output / "cuda_preflight.json").exists() or (
                output / "parity.console.log"
            ).exists():
                raise FileExistsError(
                    "Parity was already attempted; no automatic retry."
                )
            stages = ["parity"]
        else:
            cuda_gate(args, identity, common, base)
            if (output / "training_started.json").exists():
                raise FileExistsError(
                    "Training already attempted; no automatic partial resume."
                )
            control = (
                control_reference(args, identity, common, base)
                if args.control == "reuse"
                else None
            )
            publish(
                args,
                common,
                "training_started.json",
                {"control": args.control, "reused_control": control},
            )
            stages = ["position_ce"] if control else ["ce", "position_ce"]
        started, results = time.monotonic(), {}
        state = {
            "status": "running",
            "action": args.action,
            "automatic_retry": False,
            "automatic_refit": False,
            "automatic_promotion": False,
        }
        try:
            for stage in stages:
                libraries(args)
                verify_snapshot(args, common, base)
                command = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    *sys.argv[1:],
                    "--child-stage",
                    stage,
                ]
                owned_process(
                    command,
                    output / f"{stage}.console.log",
                    900 if stage == "parity" else (args.wall_minutes + 12) * 60,
                )
                if stage != "parity":
                    result = read(output / stage / "status.json")
                    base.matching(
                        output / stage / "status.json",
                        mirror / stage / "status.json",
                        common,
                    )
                    if result["status"] != "completed_fixed_endpoint":
                        raise ValueError(
                            "Partial arm cannot enter the endpoint comparison."
                        )
                    results[stage] = result
            if args.action == "train":
                control_path = Path(control["directory"]) if control else output / "ce"
                if (
                    control
                    and control_reference(args, identity, common, base) != control
                ):
                    raise ValueError("Reused CE changed during treatment training.")
                command = [
                    sys.executable,
                    str(Path(args.helpers) / "compare_per_feed.py"),
                    str(control_path / f"validation_step_{END:06d}.npz"),
                    str(output / f"position_ce/validation_step_{END:06d}.npz"),
                    "--bootstrap",
                    "2000",
                    "--seed",
                    "42",
                    "--output",
                    str(output / "paired_epoch3.json"),
                ]
                owned_process(command, output / "comparison.console.log", 180)
                common.mirror_file(output / "paired_epoch3.json", output, mirror)
                state["comparison"] = read(output / "paired_epoch3.json")
            state.update(status="completed", results=results)
        except BaseException as error:
            state.update(
                status="stopped_for_root_review",
                error=f"{type(error).__name__}: {error}",
            )
            raise
        finally:
            state.update(
                elapsed_seconds=time.monotonic() - started,
                cu_estimate=(time.monotonic() - started) / 3600 * args.cu_per_hour,
                cost_note="Wall time times supplied CU/hour, not account balance.",
            )
            publish(args, common, f"{args.action}_status.json", state)
            for log in output.glob("*.console.log"):
                common.mirror_file(log, output, mirror)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preflight", "train"))
    for name in (
        "source",
        "helpers",
        "loss-utils",
        "campaign-run",
        "campaign-mirror",
        "reference-source",
        "reference-run",
        "knots-parent",
        "data",
        "cache",
        "sidecar",
        "sidecar-mirror",
        "run",
        "mirror",
        "parent-sha256",
        "runner-sha256",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--control", choices=("paired", "reuse"), required=True)
    parser.add_argument("--ce-run")
    parser.add_argument("--ce-mirror")
    parser.add_argument("--wall-minutes", type=float, default=120)
    parser.add_argument("--cu-per-hour", type=float, required=True)
    parser.add_argument(
        "--child-stage", choices=("parity", "ce", "position_ce"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if not 0 < args.wall_minutes <= 180 or not 0 < args.cu_per_hour < 100:
        parser.error("Use wall-minutes in(0,180] and a finite positive CU/hour.")
    if args.control == "reuse" and (not args.ce_run or not args.ce_mirror):
        parser.error(
            "Control reuse requires explicit local and persistent ordinary-CE roots."
        )
    return args


def main():
    args = parse_args()
    common, base = libraries(args)
    if args.child_stage:
        worker(args, common, base)
        return

    def interrupted(*_):
        raise InterruptedError(
            "Position reserve interrupted; stop only owned process groups."
        )

    previous = {
        sig: signal.signal(sig, interrupted) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        controller(args, common, base)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
