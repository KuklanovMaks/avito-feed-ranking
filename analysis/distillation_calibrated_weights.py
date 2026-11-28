"""Fit the weights of frozen train-only and randomized-domain scores across days."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from distillation_evaluation import KEYS, LIGHT, STUDENT, export
from distillation_margins import margin_blend, standardize
from distillation_seed_pair import HERE, REFERENCE, compare, test_base
from distillation_transport import exposure_bins
from trajectory_rerank import Slates, aligned


PRIOR = np.array([1 / 3, 1 / 12, 1 / 12, 1 / 4, 1 / 4])


def components(data, file):
    scores = data.frame[KEYS].merge(
        pd.read_parquet(file), on=KEYS, how="left", validate="one_to_one"
    )
    train = standardize(data, scores.trainonly.to_numpy())
    adapted = standardize(data, scores.adapted.to_numpy())
    avg = (train + adapted) / 2
    member = standardize(data, avg)
    # A contrast changes the mixture of train-only and adapted forecasts while
    # preserving the original member exactly when both checkpoints have equal weight.
    centered = avg - (np.add.reduceat(avg, data.start) / data.size)[data.owner]
    sd = np.sqrt(np.add.reduceat(centered**2, data.start) / data.size)
    contrast = (adapted - train) / (2 * np.maximum(sd[data.owner], 1e-6))
    return member, contrast


def design(base, light, light_difference, student, student_difference):
    anchor = (base - light / 6 - student / 2) * 3
    return np.column_stack(
        [
            anchor,
            light - light_difference,
            light + light_difference,
            student - student_difference,
            student + student_difference,
        ]
    )


def fit_weights(data, features, train_feeds):
    rows = train_feeds[data.owner]
    x = np.ascontiguousarray(features[rows])
    y = data.frame.target.to_numpy()[rows]
    sizes = data.size[train_feeds]
    starts = np.r_[0, sizes.cumsum()[:-1]]
    group = np.repeat(np.arange(len(sizes)), sizes)
    positives = np.add.reduceat(y.astype(int), starts)
    discount = 1 / np.log2(2 + np.arange(sizes.max()))
    ideal = np.maximum(np.r_[0.0, discount.cumsum()][positives], 1.0)
    target = y / ideal[group]
    mass = positives / ideal

    def objective(weights):
        scores = x @ weights
        scores -= np.maximum.reduceat(scores, starts)[group]
        exp = np.exp(scores)
        normalizer = np.add.reduceat(exp, starts)
        loss = (mass @ np.log(normalizer) - target @ scores) / len(sizes)
        grad = x.T @ (mass[group] * exp / normalizer[group] - target) / len(sizes)
        # Weak shrinkage reduces variance for highly correlated checkpoints.
        offset = weights - PRIOR
        return loss + 0.01 * (offset @ offset), grad + 0.02 * offset

    result = minimize(
        objective,
        PRIOR,
        method="SLSQP",
        jac=True,
        bounds=[(0.0, 1.0)] * len(PRIOR),
        constraints=[
            {"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}
        ],
        options={"ftol": 1e-11},
    )
    if not result.success:
        raise ValueError(result.message)
    return result.x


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
    light, light_diff = components(val, args.downloads / f"val_{LIGHT}.parquet")
    first, first_diff = components(val, args.downloads / f"val_{STUDENT}.parquet")
    trajectory = json.loads(
        (HERE / "trajectory_results_20261126/trajectory_slate_metrics.json").read_text()
    )
    reference = json.loads((REFERENCE / "margin_validation.json").read_text())
    days = (val.frame.timestamp.to_numpy()[val.start] + 10800) // 86400
    users = val.frame.user_id.to_numpy()[val.start]
    report = {}
    for split, fit_day, day in (("forward", 20718, 20720), ("reverse", 20720, 20718)):
        held = days == day
        fit = (days == fit_day) & ~np.isin(users, users[held & (users != 0)])
        ranked = val.score(
            val.frame.residual_score.to_numpy(), np.array(trajectory[split]["weights"])
        )
        base = margin_blend(val, ranked, val.frame.single_score.to_numpy(), light, first)
        x = design(base, light, light_diff, first, first_diff)
        weights = fit_weights(val, x, fit)
        metrics = compare(val, base, base + x @ (weights - PRIOR), held, val_bin, mass)
        if (
            abs(
                metrics["ndcg"]["all"]["baseline"]
                - reference[split]["vs_submitted"]["all"]["candidate"]
            )
            > 1e-10
        ):
            raise ValueError("Incumbent validation mismatch")
        report[split] = {**metrics, "weights": weights.tolist(), "fit_feeds": int(fit.sum())}
    admitted = all(
        day["ndcg"]["all"]["delta"] > 0 and day["test_mix"]["transported_delta"] > 0
        for day in report.values()
    )
    report["admitted"] = admitted
    if admitted:
        ranked = val.score(
            val.frame.residual_score.to_numpy(), np.asarray(trajectory["refit_weights"])
        )
        base = margin_blend(val, ranked, val.frame.single_score.to_numpy(), light, first)
        x = design(base, light, light_diff, first, first_diff)
        weights = fit_weights(val, x, np.ones(len(days), dtype=bool))
        light, light_diff = components(test, args.downloads / f"test_{LIGHT}.parquet")
        first, first_diff = components(test, args.downloads / f"test_{STUDENT}.parquet")
        base = test_base(test, args.downloads, first)
        x = design(base, light, light_diff, first, first_diff)
        export(
            test, anchor, base + x @ (weights - PRIOR), args.out / "distilled_calibrated.parquet"
        )
        report["refit_weights"] = weights.tolist()
    (args.out / "calibrated_validation.json").write_text(json.dumps(report, indent=2))
    print({k: report[k]["ndcg"]["all"]["delta"] for k in ("forward", "reverse")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("downloads", "trajectory", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    with threadpool_limits(2):
        run(parser.parse_args())
