"""Train one six-epoch second teacher and one wide student from two independent views."""

import argparse
import gc
import hashlib
import json
import os
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

import host_split
import resumable_member
from avito_ranker.data.flatten import read_feeds, read_flat
from avito_ranker.model import load_ranker
from avito_ranker.paths import path, recipe_dir
from avito_ranker.training import train
from avito_ranker.training.predict import predict
from reproduce import adapted_predictions


LIGHT = "kd_light6_s268"
STUDENT = "kd_full192_pair_s126"
SECOND_STUDENT = "kd_full192_pair_s127"
BASE_DIGEST = "3e1b94c981453d9349151cacf1ba69e1b1ab44016d0c22c336602fa25b8732ed"


def validate_inputs(parent, reference_ndcg):
    model = load_ranker(parent, "cuda")
    ref = host_split.loader.load_split("val", model.config.view, "cuda")
    stream = host_split.HostSplit("val", model.config.view, "cuda")
    rng = np.random.default_rng(1126)
    ids = np.r_[
        np.argmin(ref.feed_sizes),
        np.argmax(ref.feed_sizes),
        rng.choice(ref.n_feeds, 30, replace=False),
    ]
    expected, actual = ref.gather(ids), stream.gather(ids)
    for field in fields(expected):
        left, right = getattr(expected, field.name), getattr(actual, field.name)
        if left is not None and (right is None or not torch.equal(left, right)):
            raise ValueError(f"Host loading changed {field.name}")
    _, score = train.validation_ndcg(model, ref)
    if abs(score - reference_ndcg) > 0.00015:
        raise ValueError(f"Rebuilt parent validation differs: {score}")
    print("Verified parent NDCG and host batches:", score, flush=True)
    return score


def fit(name, recipe_file, seed, stages, epochs):
    recipe = train.TrainingRecipe.read(recipe_dir() / recipe_file)
    if name in (STUDENT, SECOND_STUDENT):
        recipe = replace(recipe, teacher="pair_compact")
    recipe = replace(recipe, epochs=epochs)
    args = SimpleNamespace(
        device="cuda:0", member=name, seed=seed, out_dir=stages, resume_dir=stages / "resume"
    )
    with patch.object(train, "load_split", host_split.load_split):
        resumable_member.execute(recipe, args)
    gc.collect()
    torch.cuda.empty_cache()


def dump_scores(checkpoint, output):
    if output.exists():
        return
    model = load_ranker(checkpoint, "cuda")
    data = host_split.load_split("train", model.config.view, "cuda")
    data.set_domain_mix(train.read_exploration_probability(data.feed_sizes))
    scores = predict(model, data, max_candidates=32768, max_feeds=512, tf32=False)
    if not np.isfinite(scores).all():
        raise ValueError(f"Non-finite teacher scores: {checkpoint}")
    resumable_member.atomic_write(output, lambda f: np.save(f, scores))


def mean_teacher(parent, second, directory):
    destination = path("teachers.pair_compact")
    if destination.exists():
        return
    directory.mkdir(exist_ok=True, parents=True)
    for ck, name in [(parent, "full"), (second, "light")]:
        print("Scoring original train feeds with", name, flush=True)
        dump_scores(ck, directory / f"{name}.npy")
        gc.collect()
        torch.cuda.empty_cache()
    full, light = (np.load(directory / f"{view}.npy", mmap_mode="r") for view in ["full", "light"])
    feeds = read_feeds("train")
    starts = feeds["cand_off"].to_numpy().astype(np.int64)
    sizes = feeds["M"].to_numpy()
    if full.shape != light.shape or sum(map(int, sizes)) != len(full):
        raise ValueError("Teacher row counts differ")
    tmp = destination.with_suffix(".partial")
    result = np.lib.format.open_memmap(tmp, mode="w+", shape=full.shape, dtype=np.float32)
    for q in range(0, len(starts), 20000):
        count = sizes[q : q + 20000]
        a, b = int(starts[q]), int(starts[q]) + int(count.sum())
        block = (full[a:b] + light[a:b]) * 0.5
        means = np.add.reduceat(block, starts[q : q + len(count)] - a, dtype=np.float64) / count
        result[a:b] = block - np.repeat(means, count)
    result.flush()
    del result
    tmp.replace(destination)


def export(name, stages, out):
    model = stages / "checkpoints" / (name + ".pt")
    adapted_predictions(model, name, "compact")
    for split, adapted in [("val", "val_oof"), ("test", "test")]:
        feeds = read_feeds(split)
        counts = feeds["M"].to_numpy()
        directory = stages / "predictions"
        base = np.load(directory / f"nn_{name}_trainonly_{split}.npy")
        ft = np.load(directory / f"nn_{name}_n2cpv3s3_{adapted}.npy")
        table = pa.table(
            {
                "feed_id": np.repeat(feeds["feed_id"].to_numpy(), counts),
                "item_id": read_flat(split, "cand_item_id"),
                "trainonly": base,
                "adapted": ft,
            }
        )
        dest = out / f"{split}_{name}.parquet"
        pq.write_table(table, dest.with_suffix(".partial"), compression="zstd")
        dest.with_suffix(".partial").replace(dest)


def export_last(stages, out):
    saved = torch.load(
        stages / "resume" / STUDENT / "last.pt", map_location="cpu", weights_only=True
    )
    if saved["step"] != saved["total"] or saved["identity"]["member"] != STUDENT:
        raise ValueError("Expected the completed first student at its last step")
    model = load_ranker(stages / "checkpoints" / (STUDENT + ".pt"), "cuda")
    model.load_state_dict(saved["model"])
    del saved
    for split in ("val", "test"):
        data = host_split.load_split(split, model.config.view, "cuda")
        scores = predict(model, data)
        feeds = read_feeds(split)
        table = pa.table(
            {
                "feed_id": np.repeat(feeds["feed_id"].to_numpy(), feeds["M"].to_numpy()),
                "item_id": read_flat(split, "cand_item_id"),
                "last": scores,
            }
        )
        dest = out / f"{split}_{STUDENT}_last.parquet"
        pq.write_table(table, dest.with_suffix(".partial"), compression="zstd")
        dest.with_suffix(".partial").replace(dest)
        del data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "check",
            "light",
            "teacher",
            "student",
            "export_light",
            "export_student",
            "second_student",
            "export_second",
            "export_last",
        ],
    )
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent-sha256", default=BASE_DIGEST)
    parser.add_argument("--reference-ndcg", type=float, default=0.3941986526842342)
    args = parser.parse_args()
    if hashlib.sha256(args.parent.read_bytes()).hexdigest() != args.parent_sha256:
        raise ValueError("Unexpected base teacher")
    if (
        hashlib.sha256(Path(train.__file__).read_bytes()).hexdigest()
        != resumable_member.TRAIN_SHA256
    ):
        raise ValueError("Unexpected upstream training code")
    args.out.mkdir(exist_ok=True, parents=True)
    stages = path("outputs.runs")
    if args.stage == "check":
        score = validate_inputs(args.parent, args.reference_ndcg)
        (args.out / "parent_check.json").write_text(
            json.dumps({"val_ndcg": score, "base_sha256": args.parent_sha256})
        )
    elif args.stage == "light":
        fit(LIGHT, "teacher_hard_label_popularity_light.toml", 268, stages, 6)
    elif args.stage == "teacher":
        mean_teacher(
            args.parent,
            stages / "checkpoints" / f"{LIGHT}.pt",
            path("teachers.pair_compact").parent,
        )
    elif args.stage == "student":
        fit(STUDENT, "student_wide_holdout.toml", 126, stages, 10)
    elif args.stage == "second_student":
        fit(SECOND_STUDENT, "student_wide_holdout.toml", 127, stages, 10)
    elif args.stage == "export_second":
        export(SECOND_STUDENT, stages, args.out)
    elif args.stage == "export_last":
        export_last(stages, args.out)
    else:
        export(LIGHT if args.stage == "export_light" else STUDENT, stages, args.out)


if __name__ == "__main__":
    main()
