"""Check if the change in feed length and prior exposure explains the public gap."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from distillation_evaluation import KEYS, LIGHT, STUDENT, blend, member, submission_scores
from trajectory_rerank import Slates, aligned


def exposure_bins(frame, starts, sizes, file):
    views = pd.read_parquet(file, columns=KEYS + ["prior_views"])
    values = (
        frame[KEYS].merge(views, on=KEYS, how="left", sort=False, validate="one_to_one").prior_views
    )
    if values.isna().any():
        raise ValueError("Missing opportunity counts")
    cold = np.add.reduceat((values.to_numpy() == 0).astype(int), starts) / sizes
    length_bin = np.searchsorted([10, 30, 60, 100, 150], sizes, side="right")
    exposure_bin = np.searchsorted([0.25, 0.5, 0.75], cold, side="right")
    return length_bin * 4 + exposure_bin


def contributions(data, scores):
    order = np.lexsort((data.frame.item_id.to_numpy(), -scores, data.owner))
    y = data.frame.target.to_numpy(dtype=int)
    discount = 1 / np.log2(2 + np.arange(data.size.max()))
    positive = np.add.reduceat(y, data.start)
    denominator = np.r_[0.0, discount.cumsum()][positive]
    gain = y[order] * discount[data.pos]

    def per_feed(mask):
        dcg = np.add.reduceat(gain * mask, data.start)
        return np.divide(dcg, denominator, out=np.zeros_like(dcg), where=denominator > 0)

    return np.stack(
        [
            per_feed(data.pos == 0),
            per_feed((data.pos > 0) & (data.pos < 10)),
            per_feed(data.pos >= 10),
        ],
        axis=1,
    )


def summarize(delta, val_bins, test_mass, held):
    counts = np.bincount(val_bins[held], minlength=len(test_mass))
    supported = counts > 0
    support_mass = float(test_mass[supported].sum())
    weight = test_mass[val_bins[held]] / counts[val_bins[held]] / support_mass
    parts = delta[held]
    plain = parts.mean(axis=0)
    transported = weight @ parts
    return {
        "observed_delta": float(plain.sum()),
        "transported_delta": float(transported.sum()),
        "observed_by_position_1_2to10_rest": plain.tolist(),
        "transported_by_position_1_2to10_rest": transported.tolist(),
        "covered_test_fraction": support_mass,
        "effective_validation_feeds": float(1 / (weight @ weight)),
    }


def main(args):
    anchor = pd.read_parquet(args.downloads / "avito_validation_scores.parquet")
    val = Slates(aligned(anchor, args.trajectory / "val_trajectory.parquet", supervised=True))
    val_bins = exposure_bins(
        val.frame, val.start, val.size, args.trajectory / "val_exposure.parquet"
    )
    test = pd.read_parquet(
        args.downloads / "residual_trajectory_slate.parquet", columns=KEYS
    ).sort_values(KEYS)
    ids = test.feed_id.to_numpy()
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    test_bins = exposure_bins(
        test, starts, np.diff(np.r_[starts, len(ids)]), args.trajectory / "test_exposure.parquet"
    )
    test_mass = np.bincount(test_bins, minlength=24) / len(starts)
    dates = (val.frame.timestamp.to_numpy()[val.start] + 10800) // 86400
    old = json.loads(args.incumbent_metrics.read_text())
    _, light = member(val, args.downloads / f"val_{LIGHT}.parquet")
    raw, student = (
        member(val, args.downloads / f"val_{STUDENT}.parquet") if args.student else (None, None)
    )
    result = {}
    for split, day in [("forward", 20720), ("reverse", 20718)]:
        held = dates == day
        anchor = val.score(val.frame.residual_score.to_numpy(), np.asarray(old[split]["weights"]))
        baseline = contributions(val, submission_scores(val, anchor))
        pool = blend(val.percentile_logits(anchor), light, student)
        delta = contributions(val, submission_scores(val, pool)) - baseline
        result[split] = {"pool": summarize(delta, val_bins, test_mass, held)}
        if args.student:
            delta = contributions(val, submission_scores(val, raw)) - baseline
            result[split]["student"] = summarize(delta, val_bins, test_mass, held)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("downloads", "trajectory", "incumbent-metrics", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--student", action="store_true")
    main(parser.parse_args())
