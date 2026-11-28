"""Use the same ensemble weights while retaining the members' within-feed score gaps."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from distillation_evaluation import KEYS, LIGHT, STUDENT, blend, export, submission_scores
from distillation_transport import contributions, exposure_bins, summarize
from trajectory_rerank import Slates, aligned


def standardize(data, values):
    values = values.astype(np.float64)
    centered = values - (np.add.reduceat(values, data.start) / data.size)[data.owner]
    variance = np.add.reduceat(centered**2, data.start) / data.size
    return centered / np.maximum(np.sqrt(variance[data.owner]), 1e-6)


def member_scores(data, file):
    rows = data.frame[KEYS].merge(
        pd.read_parquet(file), on=KEYS, validate="one_to_one", how="left", sort=False
    )
    if not np.isfinite(rows[["trainonly", "adapted"]].to_numpy()).all():
        raise ValueError(f"Incomplete logits in {file}")
    train = standardize(data, rows.trainonly.to_numpy())
    adapted = standardize(data, rows.adapted.to_numpy())
    return standardize(data, 0.5 * (train + adapted))


def margin_blend(data, anchor, single, light, student):
    # The published incumbent contains ordinal ranks. Give its ordering the
    # empirical gaps of its original neural component within that same feed.
    item = data.frame.item_id.to_numpy()
    anchor_order = np.lexsort((item, anchor, data.owner))
    single_order = np.lexsort((item, single, data.owner))
    restored = np.empty(len(item))
    restored[anchor_order] = standardize(data, single)[single_order]
    return blend(restored, light, student)


def run(args):
    downloads, signals = args.downloads, args.trajectory
    cached = json.loads(args.incumbent_metrics.read_text())
    exact = json.loads((args.out / "distilled_pair_validation.json").read_text())
    base = pd.read_parquet(downloads / "avito_validation_scores.parquet")
    val = Slates(aligned(base, signals / "val_trajectory.parquet", supervised=True))
    light, student = [
        member_scores(val, downloads / f"val_{name}.parquet") for name in (LIGHT, STUDENT)
    ]
    val_bins = exposure_bins(val.frame, val.start, val.size, signals / "val_exposure.parquet")
    test_anchor = pd.read_parquet(downloads / "residual_trajectory_slate.parquet")
    test = Slates(aligned(test_anchor, signals / "test_trajectory.parquet"))
    test_bins = exposure_bins(test.frame, test.start, test.size, signals / "test_exposure.parquet")
    test_mass = np.bincount(test_bins, minlength=24) / len(test.feed)
    dates = (val.frame.timestamp.to_numpy()[val.start] + 10800) // 86400
    report = {}
    for split, day in (("forward", 20720), ("reverse", 20718)):
        held = dates == day
        anchor = val.score(
            val.frame.residual_score.to_numpy(), np.asarray(cached[split]["weights"])
        )
        rank_pool = blend(
            val.percentile_logits(anchor),
            val.percentile_logits(light),
            val.percentile_logits(student),
        )
        control = submission_scores(val, rank_pool)
        proposed = submission_scores(
            val, margin_blend(val, anchor, val.frame.single_score.to_numpy(), light, student)
        )
        delta = contributions(val, proposed) - contributions(val, control)
        observed = val.evaluate(control, proposed, held)
        if (
            abs(observed["all"]["baseline"] - exact[split]["vs_submission"]["all"]["candidate"])
            > 1e-10
        ):
            raise ValueError("The control differs from the submitted 0.392723 file")
        report[split] = {
            "vs_submitted": observed,
            "exposure_length_weighted": summarize(delta, val_bins, test_mass, held),
        }
    (args.out / "margin_validation.json").write_text(json.dumps(report, indent=2))
    admitted = all(
        v["vs_submitted"]["all"]["delta"] > 0
        and v["exposure_length_weighted"]["transported_delta"] > 0
        for v in report.values()
    )
    if not admitted or not args.export:
        print("Consistent margin improvement:", admitted)
        return
    # Upstream flat row order is shared by the new exports and archived W5 arrays.
    flat = pd.read_parquet(downloads / f"test_{STUDENT}.parquet", columns=KEYS)
    prefix = "nn_w5_e10_base_s951"
    flat["trainonly"] = np.load(downloads / f"{prefix}_trainonly_test.npy")
    flat["adapted"] = np.load(downloads / f"{prefix}_n2cpv3s3_test.npy")
    ordered = test.frame[KEYS].merge(flat, on=KEYS, validate="one_to_one", how="left", sort=False)
    single = standardize(test, ordered.trainonly.to_numpy()) + standardize(
        test, ordered.adapted.to_numpy()
    )
    published = (
        test.frame[KEYS]
        .merge(
            pd.read_parquet(downloads / "single.parquet"),
            on=KEYS,
            how="left",
            validate="one_to_one",
            sort=False,
        )
        .score.to_numpy()
    )
    agreement = np.mean(submission_scores(test, single) == published)
    if not np.isfinite(single).all() or agreement < 0.999:
        raise ValueError(f"Test score spacing does not reproduce W5 order ({agreement})")
    light, student = [
        member_scores(test, downloads / f"test_{name}.parquet") for name in (LIGHT, STUDENT)
    ]
    scores = margin_blend(test, test.frame.score.to_numpy(), single, light, student)
    export(test, test_anchor, scores, args.out / "distilled_margins.parquet")
    print("Verified W5 order agreement:", agreement)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("downloads", "trajectory", "incumbent-metrics", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--export", action="store_true")
    with threadpool_limits(2):
        run(parser.parse_args())
