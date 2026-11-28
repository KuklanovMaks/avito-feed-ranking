"""Train one Baseline Opus member with restartable optimizer and output stages.

Run from the pinned public checkout. Supply durable paths for --out-dir and
--resume-dir on Colab. The training loop follows the MIT-licensed upstream
recipe at aeb69b77; see LICENSE-upstream.txt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

sys.path.insert(0, str(Path.cwd()))
from avito_ranker.model.checkpoint import save_checkpoint
from avito_ranker.training import train as upstream

REVISION = "aeb69b77d3c23fc5ce05d126a0899a65fe4e7027"
TRAIN_SHA256 = "eecd198675d678b8a0c5b8b05114c025cf9b2517c79b2258993f158e85c5460e"


def atomic_write(destination, writer):
    """Close and flush a sibling file before replacing its public name."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, destination)
    finally:
        Path(name).unlink(missing_ok=True)


def file_digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sampler_state(explorer):
    return {
        "rng": explorer.rng.bit_generator.state,
        "plan": [torch.from_numpy(np.ascontiguousarray(batch)) for batch in explorer.plan],
        "position": explorer.position,
        "used": explorer.used,
    }


def rng_state(device):
    kind, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python": random.getstate(),
        "numpy": (kind, torch.from_numpy(keys.astype(np.int64)), position, has_gauss, cached),
    }


def restore(run, state, device):
    run.model.load_state_dict(state["model"])
    for optimizer, stored in zip(run.optimizers, state["optimizers"], strict=True):
        optimizer.load_state_dict(stored)
    pool = state["explorer"]
    run.explorer.rng.bit_generator.state = pool["rng"]
    run.explorer.plan = [batch.numpy() for batch in pool["plan"]]
    run.explorer.position, run.explorer.used = pool["position"], pool["used"]
    rng = state["rng"]
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)
    random.setstate(rng["python"])
    kind, keys, position, has_gauss, cached = rng["numpy"]
    np.random.set_state((kind, keys.numpy().astype(np.uint32), position, has_gauss, cached))


def plan_digest(run):
    """Verify the actual feed order, held-out feeds and exploration probabilities."""
    digest = hashlib.sha256()
    for array in (run.train.feed_sizes, run.val.feed_sizes, run.plan.exploration):
        digest.update(np.ascontiguousarray(array))
    if run.plan.holdout is not None:
        digest.update(np.ascontiguousarray(run.plan.holdout))
    for feeds in run.plan.plan:
        digest.update(len(feeds).to_bytes(4, "little"))
        digest.update(np.ascontiguousarray(feeds))
    return digest.hexdigest()


def train_steps(run, recipe, identity, last, state, device, log):
    digest = plan_digest(run)
    total = run.plan.total
    holdout = run.plan.holdout
    start, elapsed, kept, best_score, best_model = 0, 0.0, total, -math.inf, None
    if state is not None:
        if state["plan_sha256"] != digest or state["total"] != total:
            raise ValueError("The feed plan changed since the checkpoint.")
        restore(run, state, device)
        start, elapsed = state["step"], state["seconds"]
        kept, best_score, best_model = state["kept"], state["best_score"], state["best_model"]
    del state
    cu_rate = os.environ.get("COLAB_CU_PER_HOUR")
    cu_rate = float(cu_rate) if cu_rate else None
    started = time.monotonic()
    loss_sum, sampled = 0.0, 0
    run.model.train()
    for step in range(start, total):
        feeds = run.plan.plan[step]
        lr = run.schedule.learning_rate(step)
        upstream.set_learning_rate(run.optimizers, lr)
        if run.schedule.in_cooldown(step) and run.explorer.replaces():
            feeds = run.explorer.next()
        batch = run.train.gather(feeds, with_positions=True)
        weight = upstream.position_weight(
            run.schedule, step, recipe.position_weight, recipe.position_weight_end
        )
        loss = upstream.training_loss(
            run.model, batch, recipe, run.teacher, run.exploration, weight
        )
        for optimizer in run.optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(run.model.parameters(), upstream.GRADIENT_CLIP)
        for optimizer in run.optimizers:
            optimizer.step()
        if step % upstream.LOSS_SAMPLE_EVERY == 0:
            loss_sum += loss.item()
            sampled += 1

        done = step + 1
        if done % recipe.eval_every and done != total:
            continue
        _, val_score = upstream.validation_ndcg(run.model, run.val)
        held = math.nan
        if holdout is not None:
            held = upstream.holdout_ndcg(run.model, run.train, holdout, run.holdout_rows)
            if done >= recipe.select_from_step and held > best_score:
                best_score, kept = held, done
                best_model = {
                    key: value.detach().to("cpu", copy=True)
                    for key, value in run.model.state_dict().items()
                }
        seconds = elapsed + time.monotonic() - started
        snapshot = {
            "identity": identity,
            "plan_sha256": digest,
            "total": total,
            "step": done,
            "seconds": seconds,
            "model": run.model.state_dict(),
            "optimizers": [optimizer.state_dict() for optimizer in run.optimizers],
            "rng": rng_state(device),
            "explorer": sampler_state(run.explorer),
            "kept": kept,
            "best_score": best_score,
            "best_model": best_model,
        }
        atomic_write(last, partial(torch.save, snapshot))
        mean_loss = loss_sum / sampled if sampled else math.nan
        eta_hours = (time.monotonic() - started) / (done - start) * (total - done) / 3600
        cost = f" (~{eta_hours * cu_rate:.1f} CU)" if cu_rate else ""
        log(
            f"step {done}/{total} loss {mean_loss:.4f} val_ndcg {val_score:.5f} "
            f"holdout_ndcg {held:.5f} lr {lr:.2e} {seconds / 60:.1f} min, "
            f"exploration batches so far {run.explorer.used}, train ETA {eta_hours:.2f} h{cost}"
        )
        loss_sum, sampled = 0.0, 0


def output_files(files):
    return {"checkpoint": files.checkpoint, **files.predictions}


def finalize(recipe, name, seed, device, files, state, completion, log):
    """Rebuild any interrupted final publication from the completed LAST alone."""
    if state["step"] != state["total"]:
        raise ValueError("Expected a checkpoint at the final optimizer step.")
    model = upstream.Ranker(recipe.model).to(device)
    model.load_state_dict(
        state["best_model"] if state["best_model"] is not None else state["model"]
    )
    val = upstream.load_split("val", recipe.model.view, device)
    scores, val_ndcg = upstream.validation_ndcg(model, val)
    summary = {
        "kept_step": state["kept"],
        "total_steps": state["total"],
        "train_minutes": round(state["seconds"] / 60, 1),
        "val_ndcg": val_ndcg,
        "holdout_ndcg": state["best_score"] if recipe.holdout_feeds else None,
    }
    atomic_write(
        files.checkpoint,
        lambda stream: save_checkpoint(
            stream, model, name=name, seed=seed, recipe=recipe.settings(), **summary
        ),
    )
    atomic_write(
        files.predictions["val"],
        lambda stream: np.save(stream, scores.astype(np.float32, copy=False)),
    )
    del val, scores
    test = upstream.load_split("test", recipe.model.view, device)
    scores = upstream.predict(model, test)
    atomic_write(
        files.predictions["test"],
        lambda stream: np.save(stream, scores.astype(np.float32, copy=False)),
    )
    hashes = {key: file_digest(file) for key, file in output_files(files).items()}
    record = {"identity": state["identity"], "sha256": hashes, "summary": summary}
    atomic_write(completion, lambda stream: stream.write(json.dumps(record, indent=2).encode()))
    log(
        f"kept step {summary['kept_step']} val_ndcg {val_ndcg:.5f}; saved checkpoint and predictions"
    )


def execute(recipe, args):
    device = torch.device(args.device)
    name = args.member
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("The member must be a single filename component.")
    out_dir = args.out_dir or upstream.path("outputs.runs")
    files = upstream.RunFiles.under(out_dir, name)
    resume = (args.resume_dir or out_dir / "resume") / name
    resume.mkdir(parents=True, exist_ok=True)
    last, completion = resume / "last.pt", resume / "completed.json"
    identity = {
        "revision": REVISION,
        "format": 1,
        "member": name,
        "seed": args.seed,
        "device_type": device.type,
        "recipe": recipe.settings(),
        "model": recipe.model.to_dict(),
    }
    # Colab uses a single worker VM. Its local filesystem supports OS locks
    # and releases them on process death, including a disconnected runtime.
    key = hashlib.sha256(str(resume.resolve()).encode()).hexdigest()
    lock_file = Path(tempfile.gettempdir()) / f"avito-opus-{key}.lock"
    with FileLock(lock_file, timeout=0), upstream.tf32_matmul(True):
        if completion.exists():
            record = json.loads(completion.read_text())
            if record["identity"] != identity:
                raise ValueError(
                    "The completed member has a different recipe, seed or device type."
                )
            if all(
                file.is_file() and file_digest(file) == record["sha256"][key]
                for key, file in output_files(files).items()
            ):
                print(
                    f"Verified completed member {name}, val NDCG {record['summary']['val_ndcg']:.5f}."
                )
                return
        state = torch.load(last, map_location="cpu", weights_only=True) if last.is_file() else None
        if state is None:
            files.refuse_existing()
        elif state["identity"] != identity:
            raise ValueError(
                "The resumable checkpoint belongs to a different recipe, seed or device type."
            )
        log = upstream.RunLog(files.log)
        log(f"==== {time.ctime()} args: {dict(variant=name, seed=args.seed, **recipe.settings())}")
        if state is None or state["step"] < state["total"]:
            run = upstream._prepare_run(recipe, args.seed, device, log)
            if state is not None:
                log(f"resuming from completed optimizer step {state['step']}/{state['total']}")
            train_steps(run, recipe, identity, last, state, device, log)
            del run, state
            state = torch.load(last, map_location="cpu", weights_only=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            log(
                f"train-stage extra features ({recipe.model.view.n_inputs}): {upstream.input_names(recipe.model)}"
            )
        finalize(recipe, name, args.seed, device, files, state, completion, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--member", required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--resume-dir", type=Path)
    parser.add_argument("--epochs", type=float)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    source = Path(upstream.__file__).read_text(encoding="utf-8")
    if hashlib.sha256(source.encode()).hexdigest() != TRAIN_SHA256:
        raise RuntimeError(f"Run from the official Baseline Opus checkout at {REVISION}.")
    recipe = upstream.TrainingRecipe.read(args.recipe)
    if args.epochs is not None:
        recipe = replace(recipe, epochs=args.epochs)
        if recipe.holdout_feeds:
            recipe = replace(
                recipe, select_from_step=min(recipe.select_from_step, upstream.run_length(recipe))
            )
    execute(recipe, args)


if __name__ == "__main__":
    main()
