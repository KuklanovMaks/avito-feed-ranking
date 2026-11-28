"""Describe out-of-fold changes at the top of the feed and explain changed leaders."""

import itertools
import json
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
from catboost import CatBoostRanker, Pool
from residual_tree import (
    MEMBER,
    combine,
    feeds,
    groups,
    paired,
    per_feed,
    standardize,
    write_json,
)
from sklearn.model_selection import GroupKFold


def family(name):
    if name.startswith(
        (
            "h8_",
            "h32_",
            "h128_",
            "h256_",
            "decay",
            "hist_",
            "event_",
            "category_event_",
            "category_source_",
        )
    ):
        return "history"
    if name.startswith(("competitor_",)) or name.endswith("_minus_nearest_rival"):
        return "nearest_rival"
    if "_train_item_mean" in name or name == "f5_shrunk_by_support":
        return "past_item"
    if name[:2] in ("f1", "f2", "f3", "f4", "f5"):
        return "anonymous_fields"
    if name.startswith(
        (
            "nn",
            "old_tree",
            "tree_minus_",
            "leader_margin",
            "feed_top_margin",
            "base_std",
        )
    ):
        return "model_scores"
    if name.startswith(("personal_cos", "candidate_norm", "user_norm")):
        return "embeddings"
    if name in ("category", "category_fraction", "user_known", "feed_size"):
        return "feed_context"
    return "past_item"


def audit(project, work):
    out = project / "runs/residual_catboost_v1"
    saved = project / "runs/baseline_opus_aeb69b77/compact/runs/predictions"
    table = feeds(
        work / "competition",
        "val",
        ["user_id", "feed_id", "timestamp", "item_id", "target"],
    )
    meta = table.select(["user_id", "feed_id", "timestamp"]).to_pandas()
    labels = pc.list_flatten(table["target"]).to_numpy()
    base = np.load(saved / f"{MEMBER}_trainonly_val.npy")
    adapted = np.load(saved / f"{MEMBER}_n2cpv3s3_val_oof.npy")
    with np.load(out / "validation_predictions.npz") as data:
        ends, pred, delta = data["offsets"], data["score"], data["delta"]
        np.testing.assert_array_equal(meta.feed_id, data["feed_id"])
        np.testing.assert_array_equal(pc.list_flatten(table["item_id"]).to_numpy(), data["item_id"])
    ref, _ = combine(base, base, adapted, ends)
    old_tree = np.load(saved / "frozen_full80_val.npy")
    old = 0.9 * standardize(ref, ends) + 0.1 * standardize(old_tree, ends)
    old_metric = per_feed(old, labels, ends)
    diff = per_feed(pred, labels, ends) - old_metric
    report = {
        "old_10pct_oof": float(old_metric.mean()),
        "gain_vs_old_10pct": float(diff.mean()),
        "ci95_vs_old_10pct": paired(diff, meta),
    }

    before, after, gaps = [], [], []
    for start, stop in itertools.pairwise(ends):
        y = labels[start:stop]
        # Pessimistic relevance tie policy matches the competition metric.
        order = np.lexsort((y, -ref[start:stop]))
        before.append(start + order[0])
        after.append(start + np.lexsort((y, -pred[start:stop]))[0])
        gaps.append(ref[start + order[0]] - ref[start + order[1]] if len(order) > 1 else np.inf)
    before, after, gaps = np.asarray(before), np.asarray(after), np.asarray(gaps)
    changed = before != after
    improved = (labels[before] == 0) & (labels[after] > 0)
    harmed = (labels[before] > 0) & (labels[after] == 0)
    for group, mask in {
        "all": np.ones(len(meta), dtype=bool),
        "smaller_neural_margin": gaps <= np.median(gaps),
        "larger_neural_margin": gaps > np.median(gaps),
    }.items():
        if mask.any():
            report[group] = {
                "feeds": int(mask.sum()),
                "changed_leaders": int((changed & mask).sum()),
                "fixed_top1": int((improved & mask).sum()),
                "lost_top1": int((harmed & mask).sum()),
                "delta_ndcg": float(delta[mask].mean()),
            }

    signature = json.loads((out / "fold0.fit.json").read_text())["run"]
    x = np.load(work / signature[:16] / "val_features.npy", mmap_mode="r")
    names = json.loads((out / "features.json").read_text())
    cols = np.asarray([family(n) for n in names])
    # Retain signed differences: how much each feature family supported the replacement.
    contrasts = {f: np.zeros(len(meta)) for f in np.unique(cols)}
    for i, (_, valid) in enumerate(GroupKFold(5).split(meta, groups=groups(meta))):
        cases = valid[changed[valid]]
        if not len(cases):
            continue
        model = CatBoostRanker().load_model(str(out / f"fold{i}.cbm"))
        rows = np.r_[after[cases], before[cases]]
        inputs = Pool(x[rows], feature_names=names)
        values = model.get_feature_importance(inputs, type="ShapValues", thread_count=2)[:, :-1]
        diffs = values[: len(cases)] - values[len(cases) :]
        for f, contributions in contrasts.items():
            contributions[cases] = diffs[:, cols == f].sum(axis=1)
    report["mean_shap_difference_new_minus_old_leader"] = {
        key: {f: float(v[mask].mean()) for f, v in contrasts.items()}
        for key, mask in {
            "fixed": improved,
            "lost": harmed,
            "all_changes": changed,
        }.items()
        if mask.any()
    }
    write_json(out / "correction_report.json", report)
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            audit(
                Path("/content/drive/MyDrive/avito_ml_2026"),
                Path("/content/avito_residual"),
            ),
            indent=2,
        )
    )
