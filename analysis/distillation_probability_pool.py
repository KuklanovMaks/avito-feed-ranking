"""Compare averaging candidate probabilities with averaging standardized scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

from distillation_evaluation import LIGHT, STUDENT, export
from distillation_margins import margin_blend, member_scores
from distillation_seed_pair import HERE, REFERENCE, compare, test_base
from distillation_transport import exposure_bins
from trajectory_rerank import Slates, aligned


WEIGHTS = (1 / 3, 1 / 6, 1 / 2)


def calibrate(data, members, fit):
    target = data.frame.target.to_numpy()
    positives = np.add.reduceat(target.astype(int), data.start)
    discount = 1 / np.log2(2 + np.arange(data.size.max()))
    ideal = np.r_[0.0, discount.cumsum()][positives]
    feed_weight = positives / np.maximum(ideal, 1.0)
    scales = []
    for score in members:
        centered = score - np.maximum.reduceat(score, data.start)[data.owner]
        clicked = np.add.reduceat(centered * target, data.start) / np.maximum(ideal, 1.0)

        def loss(scale):
            log_norm = np.log(np.add.reduceat(np.exp(scale * centered), data.start))
            return (feed_weight * log_norm - scale * clicked)[fit].mean()

        fit_scale = minimize_scalar(loss, bounds=(0.02, 4), method="bounded")
        if not fit_scale.success:
            raise ValueError("Temperature calibration did not converge")
        scales.append(float(fit_scale.x))
    return scales


def probabilities(data, members, scales):
    pooled = np.zeros(len(data.frame))
    for weight, scale, score in zip(WEIGHTS, scales, members, strict=True):
        exp = np.exp(scale * (score - np.maximum.reduceat(score, data.start)[data.owner]))
        pooled += weight * exp / np.add.reduceat(exp, data.start)[data.owner]
    return pooled


def members_from_base(base, light, first):
    # Recover the exact first member's score scale from the linear combination.
    anchor = (base - light * WEIGHTS[1] - first * WEIGHTS[2]) / WEIGHTS[0]
    return anchor, light, first


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    raw = pd.read_parquet(args.downloads / "avito_validation_scores.parquet")
    val = Slates(aligned(raw, args.trajectory / "val_trajectory.parquet", supervised=True))
    anchor = pd.read_parquet(args.downloads / "residual_trajectory_slate.parquet")
    test = Slates(aligned(anchor, args.trajectory / "test_trajectory.parquet"))
    test_bin = exposure_bins(
        test.frame, test.start, test.size, args.trajectory / "test_exposure.parquet"
    )
    val_bin = exposure_bins(
        val.frame, val.start, val.size, args.trajectory / "val_exposure.parquet"
    )
    mass = np.bincount(test_bin, minlength=24) / len(test.feed)
    light, first = [
        member_scores(val, args.downloads / f"val_{m}.parquet") for m in (LIGHT, STUDENT)
    ]
    weights = json.loads(
        (HERE / "trajectory_results_20261126/trajectory_slate_metrics.json").read_text()
    )
    reference = json.loads((REFERENCE / "margin_validation.json").read_text())
    days = (val.frame.timestamp.to_numpy()[val.start] + 10800) // 86400
    users = val.frame.user_id.to_numpy()[val.start]
    report = {}
    for split, train_day, day in (("forward", 20718, 20720), ("reverse", 20720, 20718)):
        held = days == day
        fit = (days == train_day) & ~np.isin(users, users[held & (users != 0)])
        ranked = val.score(val.frame.residual_score.to_numpy(), np.array(weights[split]["weights"]))
        base = margin_blend(val, ranked, val.frame.single_score.to_numpy(), light, first)
        members = members_from_base(base, light, first)
        scales = calibrate(val, members, fit)
        observed = compare(val, base, probabilities(val, members, scales), held, val_bin, mass)
        if (
            abs(
                observed["ndcg"]["all"]["baseline"]
                - reference[split]["vs_submitted"]["all"]["candidate"]
            )
            > 1e-10
        ):
            raise ValueError("Could not reproduce the incumbent")
        report[split] = {**observed, "inverse_temperatures": scales, "fit_feeds": int(fit.sum())}
    admitted = all(
        day["ndcg"]["all"]["delta"] > 0 and day["test_mix"]["transported_delta"] > 0
        for day in report.values()
    )
    report["admitted"] = admitted
    if admitted:
        ranked = val.score(val.frame.residual_score.to_numpy(), np.array(weights["refit_weights"]))
        base = margin_blend(val, ranked, val.frame.single_score.to_numpy(), light, first)
        scales = calibrate(
            val, members_from_base(base, light, first), np.ones(len(days), dtype=bool)
        )
        first, light = [
            member_scores(test, args.downloads / f"test_{m}.parquet") for m in (STUDENT, LIGHT)
        ]
        base = test_base(test, args.downloads, first)
        candidate = probabilities(test, members_from_base(base, light, first), scales)
        export(test, anchor, candidate, args.out / "distilled_probabilities.parquet")
        report["refit_inverse_temperatures"] = scales
    (args.out / "probability_validation.json").write_text(json.dumps(report, indent=2))
    print({key: report[key]["ndcg"]["all"]["delta"] for key in ("forward", "reverse")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("downloads", "trajectory", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    with threadpool_limits(2):
        run(parser.parse_args())
