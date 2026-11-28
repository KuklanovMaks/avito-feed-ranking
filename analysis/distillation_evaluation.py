"""Compare predeclared neural pools to the public 0.39060518 submission."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from trajectory_rerank import Slates, aligned


KEYS = ["feed_id", "item_id"]
LIGHT = "kd_light6_s268"
STUDENT = "kd_full192_pair_s126"


def member(data, file):
    rows = data.frame[KEYS].merge(
        pd.read_parquet(file), on=KEYS, how="left", sort=False, validate="one_to_one"
    )
    if not np.isfinite(rows[["trainonly", "adapted"]].values).all():
        raise ValueError(f"Missing model scores in {file}")

    def standardize(v):
        v = v.astype("float64")
        v -= (np.add.reduceat(v, data.start) / data.size)[data.owner]
        sd = np.sqrt(np.add.reduceat(v * v, data.start) / data.size)[data.owner]
        return v / np.maximum(sd, 1e-6)

    raw = rows.trainonly.to_numpy()
    combined = standardize(raw) + standardize(rows.adapted.to_numpy())
    return raw, data.percentile_logits(combined)


def blend(anchor, light, student=None):
    if student is None:
        return 0.5 * anchor + 0.5 * light
    return anchor / 3 + light / 6 + student / 2


def submission_scores(data, scores):
    """Encode the submitted order, including ascending item ID for exact ties."""
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite ensemble scores")
    order = np.lexsort((data.frame.item_id.to_numpy(), -scores, data.owner))
    ordinal = np.empty(len(scores), np.float32)
    ordinal[order] = data.size[data.owner] - 1 - data.pos
    return ordinal


def export(data, baseline, scores, file):
    result = data.frame[KEYS].assign(score=submission_scores(data, scores))
    result = baseline[KEYS].merge(result, validate="one_to_one", sort=False)
    if len(result) != 2904806 or len(data.feed) != 28595 or not result[KEYS].equals(baseline[KEYS]):
        raise ValueError("Submission keys disagree with the accepted file")
    result.to_parquet(file, index=False)


def calculate(args):
    val = Slates(
        aligned(
            pd.read_parquet(args.downloads / "avito_validation_scores.parquet"),
            args.trajectory / "val_trajectory.parquet",
            supervised=True,
        )
    )
    artifact = json.loads((args.incumbent_metrics).read_text())
    day = (val.frame.timestamp.to_numpy()[val.start] + 10800) // 86400
    light_raw, light = member(val, args.new / f"val_{LIGHT}.parquet")
    student_raw, student = (
        member(val, args.new / f"val_{STUDENT}.parquet") if args.student else (None, None)
    )
    report = {}
    for split, epoch_day in [("forward", 20720), ("reverse", 20718)]:
        held = day == epoch_day
        weights = np.asarray(artifact[split]["weights"])
        anchor = val.score(val.frame.residual_score.to_numpy(), weights)
        scores = blend(val.percentile_logits(anchor), light, student)
        anchor_metric = artifact[split]["vs_champion"]["all"]["candidate"]
        result = val.evaluate(submission_scores(val, anchor), submission_scores(val, scores), held)
        if abs(result["all"]["baseline"] - anchor_metric) > 1e-10:
            raise ValueError("Validation anchor differs from the accepted model")
        base = val.frame.base_score.to_numpy()
        report[split] = {
            "vs_submission": result,
            "light_train_only_vs_w5": val.evaluate(base, light_raw, held)["all"],
        }
        if args.student:
            report[split]["student_train_only_vs_w5"] = val.evaluate(base, student_raw, held)["all"]
            report[split]["student_only_vs_submission"] = val.evaluate(
                submission_scores(val, anchor), submission_scores(val, student_raw), held
            )
            smaller = blend(val.percentile_logits(anchor), light)
            report[split]["student_pool_vs_light_pool"] = val.evaluate(
                submission_scores(val, smaller), submission_scores(val, scores), held
            )["all"]
    tag = "distilled_pair" if args.student else "independent_light"
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / f"{tag}_validation.json").write_text(json.dumps(report, indent=2))
    del val, light, student, light_raw, student_raw
    pool_passes = all(day["vs_submission"]["all"]["delta"] > 0 for day in report.values())
    student_passes = args.student and all(
        day["student_only_vs_submission"]["all"]["delta"] > 0 for day in report.values()
    )
    if not (pool_passes or student_passes):
        print("No consistent improvement", flush=True)
        return
    baseline = pd.read_parquet(args.downloads / "residual_trajectory_slate.parquet")
    # Slates only needs group offsets and percentile ranks for test. The existing
    # frozen trajectory columns are loaded to use precisely the validation layout.
    test = Slates(aligned(baseline, args.trajectory / "test_trajectory.parquet"))
    _, light = member(test, args.new / f"test_{LIGHT}.parquet")
    raw, student = (
        member(test, args.new / f"test_{STUDENT}.parquet") if args.student else (None, None)
    )
    if pool_passes:
        scores = blend(test.percentile_logits(test.frame.score.to_numpy()), light, student)
        export(test, baseline, scores, args.out / f"{tag}.parquet")
    if student_passes:
        export(test, baseline, raw, args.out / "distilled_student.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["downloads", "trajectory", "incumbent-metrics", "new", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--student", action="store_true")
    with threadpool_limits(2):
        calculate(parser.parse_args())
