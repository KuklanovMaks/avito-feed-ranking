"""Evaluate a second distilled student with the original ensemble weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from distillation_evaluation import KEYS, LIGHT, STUDENT, export, submission_scores
from distillation_margins import margin_blend, member_scores, standardize
from distillation_transport import contributions, exposure_bins, summarize
from trajectory_rerank import Slates, aligned


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "distillation_results_20261126"
SECOND = "kd_full192_pair_s127"


def student_changes(data, split, downloads, predictions, first_only=False):
    first_file = downloads / f"{split}_{STUDENT}.parquet"
    first = member_scores(data, first_file)
    changes = {}
    if not first_only:
        second = member_scores(data, predictions / f"{split}_{SECOND}.parquet")
        changes["two_students"] = (second - first) / 4
    last_file = predictions / f"{split}_{STUDENT}_last.parquet"
    if last_file.is_file():
        first_scores = pd.read_parquet(first_file).merge(
            pd.read_parquet(last_file), on=KEYS, how="left", validate="one_to_one"
        )
        rows = data.frame[KEYS].merge(first_scores, on=KEYS, how="left", validate="one_to_one")
        if not np.isfinite(rows[["trainonly", "adapted", "last"]].to_numpy()).all():
            raise ValueError("Incomplete first-student checkpoints")
        best = standardize(data, rows.trainonly.to_numpy())
        last = standardize(data, rows["last"].to_numpy())
        train = standardize(data, (best + last) / 2)
        smooth = standardize(data, (train + standardize(data, rows.adapted.to_numpy())) / 2)
        changes["smooth_first"] = (smooth - first) / 2
        if not first_only:
            changes["two_students_smooth"] = changes["two_students"] + (smooth - first) / 4
    if not changes:
        raise FileNotFoundError(f"Missing checkpoint predictions in {last_file}")
    return first, changes


def compare(data, baseline, candidate, held, bins, mass):
    before = submission_scores(data, baseline)
    after = submission_scores(data, candidate)
    delta = contributions(data, after) - contributions(data, before)
    top = data.size[data.owner] - 1
    y = data.frame.target.to_numpy()
    old_hit = y[before == top][held] > 0
    new_hit = y[after == top][held] > 0
    return {
        "ndcg": data.evaluate(before, after, held),
        "clicked_first_gained": int((~old_hit & new_hit).sum()),
        "clicked_first_lost": int((old_hit & ~new_hit).sum()),
        "test_mix": summarize(delta, bins, mass, held),
    }


def passes(days, name):
    return all(
        day[name]["ndcg"]["all"]["delta"] > 0 and day[name]["test_mix"]["transported_delta"] > 0
        for day in days.values()
    )


def validate(args, test_mass):
    raw = pd.read_parquet(args.downloads / "avito_validation_scores.parquet")
    val = Slates(aligned(raw, args.trajectory / "val_trajectory.parquet", supervised=True))
    light = member_scores(val, args.downloads / f"val_{LIGHT}.parquet")
    first, changes = student_changes(val, "val", args.downloads, args.predictions, args.first_only)
    bins = exposure_bins(val.frame, val.start, val.size, args.trajectory / "val_exposure.parquet")
    days = (val.frame.timestamp.to_numpy()[val.start] + 10800) // 86400
    weights = json.loads(
        (HERE / "trajectory_results_20261126/trajectory_slate_metrics.json").read_text()
    )
    reference = json.loads((REFERENCE / "margin_validation.json").read_text())
    result = {}
    for split, day in (("forward", 20720), ("reverse", 20718)):
        held = days == day
        anchor = val.score(val.frame.residual_score.to_numpy(), np.array(weights[split]["weights"]))
        base = margin_blend(val, anchor, val.frame.single_score.to_numpy(), light, first)
        metrics = {
            name: compare(val, base, base + change, held, bins, test_mass)
            for name, change in changes.items()
        }
        current = next(iter(metrics.values()))["ndcg"]["all"]["baseline"]
        if abs(current - reference[split]["vs_submitted"]["all"]["candidate"]) > 1e-10:
            raise ValueError(f"Could not reproduce the incumbent on {split}")
        if "two_students_smooth" in changes:
            metrics["smoothing_increment"] = compare(
                val,
                base + changes["two_students"],
                base + changes["two_students_smooth"],
                held,
                bins,
                test_mass,
            )
            metrics["second_increment_after_smoothing"] = compare(
                val,
                base + changes["smooth_first"],
                base + changes["two_students_smooth"],
                held,
                bins,
                test_mass,
            )
        result[split] = metrics
    selected = "incumbent"
    if "two_students" in changes and passes(result, "two_students"):
        selected = "two_students"
        if (
            "two_students_smooth" in changes
            and passes(result, "smoothing_increment")
            and passes(result, "two_students_smooth")
        ):
            selected = "two_students_smooth"
    elif "smooth_first" in changes and passes(result, "smooth_first"):
        selected = "smooth_first"
    return result, selected


def test_base(data, downloads, first):
    flat = pd.read_parquet(downloads / f"test_{STUDENT}.parquet", columns=KEYS)
    prefix = "nn_w5_e10_base_s951"
    flat["trainonly"] = np.load(downloads / f"{prefix}_trainonly_test.npy")
    flat["adapted"] = np.load(downloads / f"{prefix}_n2cpv3s3_test.npy")
    ordered = data.frame[KEYS].merge(flat, on=KEYS, how="left", validate="one_to_one")
    w5 = standardize(data, ordered.trainonly.to_numpy()) + standardize(
        data, ordered.adapted.to_numpy()
    )
    light = member_scores(data, downloads / f"test_{LIGHT}.parquet")
    base = margin_blend(data, data.frame.score.to_numpy(), w5, light, first)
    published = data.frame[KEYS].merge(
        pd.read_parquet(REFERENCE / "distilled_margins.parquet"),
        on=KEYS,
        how="left",
        validate="one_to_one",
    )
    if not np.array_equal(submission_scores(data, base), published.score.to_numpy()):
        raise ValueError("Reconstruction differs from the accepted public submission")
    return base


def run(args):
    args.out.mkdir(exist_ok=True, parents=True)
    anchor = pd.read_parquet(args.downloads / "residual_trajectory_slate.parquet")
    test = Slates(aligned(anchor, args.trajectory / "test_trajectory.parquet"))
    bins = exposure_bins(
        test.frame, test.start, test.size, args.trajectory / "test_exposure.parquet"
    )
    mass = np.bincount(bins, minlength=24) / len(test.feed)
    metrics, selected = validate(args, mass)
    first, changes = student_changes(
        test, "test", args.downloads, args.predictions, args.first_only
    )
    base = test_base(test, args.downloads, first)
    report = {
        "validation": metrics,
        "selection": selected,
        "test_rows": len(test.frame),
        "test_feeds": len(test.feed),
        "incumbent_test_order_exact": True,
    }
    challenger = selected
    if selected == "incumbent" and args.export_challenger and not args.first_only:
        challenger = "two_students"
        report["public_challenger"] = challenger
    if challenger != "incumbent":
        file = args.out / f"distilled_{challenger}.parquet"
        export(test, anchor, base + changes[challenger], file)
        report["submission"] = file.name
    report_file = (
        "first_checkpoint_validation.json" if args.first_only else "seed_pair_validation.json"
    )
    (args.out / report_file).write_text(json.dumps(report, indent=2))
    print(selected, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("downloads", "trajectory", "predictions", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--first-only", action="store_true")
    parser.add_argument(
        "--export-challenger",
        action="store_true",
        help="Export the prespecified equal-seed pair for a public comparison even if the validation days disagree.",
    )
    with threadpool_limits(2):
        run(parser.parse_args())
