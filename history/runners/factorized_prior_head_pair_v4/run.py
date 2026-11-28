"""Explicit prepare / disposable CUDA preflight / fixed treatment continuation.

This reserve never starts another phase automatically, substitutes a control,
retries partial work, promotes a model or refits it.
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "2"

from prior_lifecycle import cleanup_group
from prior_runtime import (
    ELIGIBLE,
    END,
    GPU_LOCK,
    START,
    bootstrap,
    canonical,
    context,
    digest,
    endpoint,
    matching,
    prepare,
    publish,
    read,
    sha,
    verify,
)


def lock_paths(args):
    output = Path(args.run).resolve()
    own = output.parent / f".{output.name}.lock"
    return (own,) if args.phase == "prepare" else (own, Path(GPU_LOCK))


def inherited_leases(args):
    import fcntl

    descriptors = tuple(map(int, args.lease_fds.split(",")))
    paths = lock_paths(args)
    if len(descriptors) != len(paths) or len(set(descriptors)) != len(paths):
        raise ValueError("Worker must inherit every exact controller lease.")
    for descriptor, path in zip(descriptors, paths):
        bound, expected = os.fstat(descriptor), path.stat()
        if (bound.st_dev, bound.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError("Inherited lease descriptor points at the wrong file.")
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return descriptors


def owned(args, seconds, lease_fds):
    environment = {**os.environ, "PRIOR_CONTROLLER_PID": str(os.getpid())}
    if args.phase == "prepare":
        environment["CUDA_VISIBLE_DEVICES"] = ""
    if args.phase == "preflight":
        environment["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    with (Path(args.run) / f"{args.phase}.console.log").open(
        "x", encoding="utf-8"
    ) as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
                "--child",
                "--lease-fds",
                ",".join(map(str, lease_fds)),
            ],
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=lease_fds,
        )
        try:
            try:
                code = process.wait(timeout=seconds)
            except BaseException:
                if process.poll() is None:
                    # Keep DataLoader workers alive until the training process saves
                    # its next complete optimizer group and shuts them down normally.
                    os.kill(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=180)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=15)
                raise
            if code:
                raise RuntimeError(
                    f"Owned {args.phase} child exited{code}; no retry or fallback."
                )
        finally:
            # Keep inherited leases until every owned descendant is gone.
            cleanup_group(process.pid)


def require_gate(args, identity):
    path = Path(args.run) / "cuda_preflight.json"
    checkpoint = matching(path, Path(args.mirror) / path.name)
    gate = read(path)
    if not gate.get("correctness_passed") or gate["identity_sha256"] != digest(
        identity
    ):
        raise ValueError("Actual native CUDA no-op/control parity has not passed.")
    if gate["status"] == "needs_throughput_review":
        if args.reviewed_preflight_sha256 != checkpoint:
            raise ValueError(
                "Measured overhead requires root review of this exact report SHA."
            )
    elif gate["status"] != "passed":
        raise ValueError("Preflight did not complete.")
    return {
        "sha256": checkpoint,
        "status": gate["status"],
        "reviewed_sha256": args.reviewed_preflight_sha256,
    }


def train(args, identity, ctx):
    import torch
    from prior_adapter import inference_model, trainer_type
    from training import BoundaryLoader, StopRequested

    saved = torch.load(
        Path(args.run) / "initial_outcomes.pt", map_location="cpu", weights_only=False
    )
    gate = require_gate(args, identity)
    run, mirror = Path(args.run) / "outcomes", Path(args.mirror) / "outcomes"
    if run.exists() or mirror.exists():
        raise FileExistsError(
            "A treatment already started; partial replay is unsupported."
        )
    with torch.random.fork_rng(devices=[]):
        model = inference_model(saved, identity["feature_contract"], args.runner_sha256)
    trainer = trainer_type()(
        model,
        saved["knots"],
        run,
        mirror_dir=mirror,
        config=ctx.config,
        campaign_sha=saved["metadata"]["signal_campaign_sha256"],
        migrated_metadata=saved["metadata"],
        pair_identity={"identity": identity, "cuda_preflight": gate},
    )
    loader = BoundaryLoader(ctx.loaders["train"], trainer, time.monotonic() + 150 * 60)
    previous = {
        sig: signal.signal(sig, loader.request_stop)
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    started = time.monotonic()
    state = {
        "status": "running",
        "automatic_promotion": False,
        "automatic_refit": False,
    }
    publish(args, "outcomes/status.json", state)
    try:
        trainer.fit(
            loader,
            ctx.stores["train"],
            ctx.loaders["val"],
            ctx.stores["val"],
            resume=Path(args.run) / "initial_outcomes.pt",
            extend_to_epochs=4,
        )
        final = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        if (
            tuple(final[k] for k in ("step", "epoch", "next_group", "seen_feeds"))
            != (END, 4, 0, 4 * ELIGIBLE)
            or canonical(final["metadata"]) != canonical(trainer._metadata())
            or final["metadata"]["loss_pair"] != saved["metadata"]["loss_pair"]
            or final["metadata"]["training"]["schedule_epochs"] != 3
            or not final["optimizer"]["state"]
            or any(
                not torch.equal(value.cpu(), final["model"][name])
                for name, value in trainer.model.state_dict().items()
            )
        ):
            raise ValueError(
                "Fixed LAST lost native state, migration or inherited phase lineage."
            )
        record, _ = endpoint(run, END, 4, saved["metadata"]["signal_campaign_sha256"])
        for name in (
            "last.pt",
            f"validation_step_{END:06d}.json",
            f"validation_step_{END:06d}.npz",
        ):
            matching(run / name, mirror / name)
        state.update(
            status="completed_fixed_endpoint",
            endpoint=record,
            checkpoint_sha256=sha(run / "last.pt"),
            primary_result="Fixed LAST, not inherited/selected best",
        )
    except BaseException as error:
        state.update(
            status="stopped_at_group_boundary"
            if isinstance(error, StopRequested)
            else "failed",
            step=trainer.step,
            error=f"{type(error).__name__}: {error}",
            automatic_retry=False,
        )
        raise
    finally:
        for sig, previous_handler in previous.items():
            signal.signal(sig, previous_handler)
        state["elapsed_seconds"] = time.monotonic() - started
        publish(args, "outcomes/status.json", state)


def worker(args):
    if os.environ.get("PRIOR_CONTROLLER_PID") != str(os.getppid()):
        raise RuntimeError("Only the owning locked supervisor may start a worker.")
    inherited_leases(args)
    if args.phase == "prepare":
        import torch

        if torch.cuda.is_initialized():
            raise RuntimeError("Prepare must not initialize CUDA.")

        def forbid(*unused, **kwargs):
            raise RuntimeError("CUDA is forbidden during prepare.")

        torch.cuda._lazy_init = forbid
    builder, contract = bootstrap(args)
    if args.phase == "prepare":
        prepare(args, builder, contract)
        return
    from common import require_free_gpu

    require_free_gpu()
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    identity = verify(args)
    ctx = context(args, identity, builder, contract)
    if args.phase == "preflight":
        from prior_gate import run

        run(args, identity, ctx)
    else:
        train(args, identity, ctx)


def compare(args, identity):
    import numpy as np
    from compare_per_feed import cluster_interval, load, segments, summary

    treatment = load(
        Path(args.run) / f"outcomes/validation_step_{END:06d}.npz", "ndcg_original"
    )
    for label, root, step in (
        ("matched_ce4", Path(args.ce4_run) / "ce4", END),
        ("parent_ce3", Path(args.run) / "parent_snapshot", START),
    ):
        control = load(root / f"validation_step_{step:06d}.npz", "ndcg_original")
        for key in (
            "feed_id",
            "user_id",
            "timestamp",
            "history_length",
            "candidate_count",
            "positive_count",
            "missing_user",
        ):
            if not np.array_equal(control[key], treatment[key]):
                raise ValueError(
                    "Comparison has a different full validation population."
                )
        a, b = control["ndcg_original"], treatment["ndcg_original"]
        clusters, ci = cluster_interval(b - a, control["user_id"], 2000, 42)
        publish(
            args,
            f"versus_{label}.json",
            {
                "identity_sha256": digest(identity),
                "all": summary(a, b, np.ones(len(a), bool)),
                "clusters": clusters,
                "ci95": ci,
                "descriptive_segments": segments(control, a, b),
                "limitation": "Conditional single-seed late continuation on reused development data; not causal propensity/online availability or guaranteed test gain. No model promoted.",
            },
        )


def controller(args):
    import fcntl

    from common import mirror_file

    output, mirror = Path(args.run).resolve(), Path(args.mirror).resolve()
    protected = [
        Path(getattr(args, key)).resolve()
        for key in (
            "source",
            "helpers",
            "ce4_source",
            "ce4_run",
            "ce4_mirror",
            "prior_source",
            "index_source",
            "stats_source",
            "positive_index",
            "exposure_index",
            "cache",
            "data",
        )
    ]
    if (
        output.is_relative_to(mirror)
        or mirror.is_relative_to(output)
        or any(
            p.is_relative_to(q) or q.is_relative_to(p)
            for p in (output, mirror)
            for q in protected
        )
    ):
        raise ValueError(
            "New local/Drive roots must be disjoint from all existing sources, indices and runs."
        )
    if not output.parent.is_dir() or not mirror.parent.is_dir():
        raise FileNotFoundError("Output parents must already exist.")
    if (
        str(mirror).startswith("/content/drive/")
        and not Path("/content/drive/MyDrive").is_dir()
    ):
        raise FileNotFoundError("Drive is not mounted; no local fallback.")
    with ExitStack() as stack:
        lease_fds = []
        for path in lock_paths(args):
            lock = stack.enter_context(path.open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lease_fds.append(lock.fileno())
        if args.phase == "prepare":
            if output.exists() or mirror.exists():
                raise FileExistsError(
                    "Preparation requires new roots; no overwrite or implicit recovery."
                )
            output.mkdir()
            mirror.mkdir()
        else:
            identity = verify(args)
            if args.phase == "train":
                require_gate(args, identity)
        marker = output / f"{args.phase}_started.json"
        if marker.exists():
            raise FileExistsError(
                "This phase was already attempted; root must review partial state."
            )
        publish(args, marker.name, {"automatic_retry": False})
        started = time.monotonic()
        state = {
            "phase": args.phase,
            "status": "running",
            "automatic_promotion": False,
            "automatic_refit": False,
        }
        publish(args, "status.json", state)
        try:
            owned(
                args,
                {"prepare": 600, "preflight": 900, "train": 162 * 60}[args.phase],
                tuple(lease_fds),
            )
            bootstrap(args)
            identity = verify(args)
            if args.phase == "preflight":
                state["status"] = read(output / "cuda_preflight.json")["status"]
                matching(output / "cuda_preflight.json", mirror / "cuda_preflight.json")
            elif args.phase == "train":
                if (
                    read(output / "outcomes/status.json")["status"]
                    != "completed_fixed_endpoint"
                ):
                    raise ValueError("Partial treatment cannot enter comparison.")
                compare(args, identity)
                state["status"] = "completed_fixed_comparison"
            else:
                state["status"] = "prepared_no_training"
        except BaseException as error:
            state.update(
                status="stopped_for_root_review",
                error=f"{type(error).__name__}: {error}",
            )
            raise
        finally:
            state["elapsed_seconds"] = time.monotonic() - started
            publish(args, "status.json", state)
            for path in output.glob("*.console.log"):
                mirror_file(path, output, mirror)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "preflight", "train"))
    for name in (
        "source",
        "helpers",
        "ce4-source",
        "ce4-run",
        "ce4-mirror",
        "prior-source",
        "index-source",
        "stats-source",
        "positive-index",
        "positive-index-sha256",
        "exposure-index",
        "exposure-index-sha256",
        "cache",
        "data",
        "run",
        "mirror",
        "runner-sha256",
    ):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--reviewed-preflight-sha256")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--lease-fds", help=argparse.SUPPRESS)
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    if args.child:
        worker(args)
    else:
        bootstrap(args)

        def interrupted(*unused):
            raise InterruptedError("Stop only this controller's owned child.")

        previous = {
            sig: signal.signal(sig, interrupted)
            for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            controller(args)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
