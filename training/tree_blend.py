"""Build the two fixed 10% CatBoost blends from the residual experiment."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
from catboost import CatBoostRanker
from residual_tree import (
    MEMBER,
    combine,
    export,
    feeds,
    paired,
    per_feed,
    standardize,
    write_json,
)


def blend(neural, tree, ends):
    return 0.9 * standardize(neural, ends) + 0.1 * standardize(tree, ends)


def build(project, work):
    out = project / "runs/residual_catboost_v1"
    saved = project / "runs/baseline_opus_aeb69b77/compact/runs/predictions"
    raw = work / "competition"
    results = {}
    for split in ("val", "test"):
        columns = ["feed_id", "timestamp", "user_id", "item_id"]
        if split == "val":
            columns.append("target")
        table = feeds(raw, split, columns)
        meta = table.select(columns[:3]).to_pandas()
        meta["size"] = pc.list_value_length(table["item_id"]).to_numpy()
        items = pc.list_flatten(table["item_id"]).to_numpy()
        ends = np.r_[0, meta["size"].cumsum()]
        base = np.load(saved / f"{MEMBER}_trainonly_{split}.npy")
        suffix = "val_oof" if split == "val" else "test"
        adapted = np.load(saved / f"{MEMBER}_n2cpv3s3_{suffix}.npy")
        tree = np.load(saved / f"frozen_full80_{split}.npy")
        if split == "val":
            with np.load(out / "validation_predictions.npz") as oof:
                np.testing.assert_array_equal(meta.feed_id, oof["feed_id"])
                np.testing.assert_array_equal(items, oof["item_id"])
                corrected = oof["score"]
            ref, _ = combine(base, base, adapted, ends)
            y = pc.list_flatten(table["target"]).to_numpy()
            ref_ndcg = per_feed(ref, y, ends)
            scores = {
                key: per_feed(blend(branch, tree, ends), y, ends)
                for key, branch in [
                    ("single_tree10", ref),
                    ("combined_tree10", corrected),
                ]
            }
            day = (meta.timestamp.to_numpy(dtype=np.int64) + 10800) // 86400
            for key, metric in scores.items():
                delta = metric - ref_ndcg
                results[key] = {
                    "ndcg_oof": float(metric.mean()),
                    "previous_tree_share": 0.1,
                    "delta_vs_neural": float(delta.mean()),
                    "ci95_vs_neural": paired(delta, meta),
                    "daily_vs_neural": {
                        str(d): float(delta[day == d].mean()) for d in np.unique(day)
                    },
                }
            delta = scores["combined_tree10"] - scores["single_tree10"]
            results["combined_tree10"].update(
                joint_oof=float(scores["combined_tree10"].mean()),
                delta_vs_tree10=float(delta.mean()),
                ci95_vs_tree10=paired(delta, meta),
            )
            continue

        signature = json.loads((out / "full.fit.json").read_text())["run"]
        x = np.load(work / signature[:16] / "test_features.npy", mmap_mode="r")
        model = CatBoostRanker().load_model(str(out / "full.cbm"))
        correction = np.empty(len(base), np.float32)
        for start in range(0, len(base), 65536):
            batch = slice(start, start + 65536)
            correction[batch] = model.predict(x[batch], thread_count=2)
        ref, corrected = combine(base, base + correction, adapted, ends)
        for key, branch in [("single_tree10", ref), ("combined_tree10", corrected)]:
            target = out / (key + ".parquet")
            local = work / signature[:16] / target.name
            export(raw, local, meta, items, blend(branch, tree, ends))
            checksum = hashlib.sha256(local.read_bytes()).hexdigest()
            if target.is_file():
                if hashlib.sha256(target.read_bytes()).hexdigest() != checksum:
                    raise ValueError(f"Existing submission differs from the rebuilt {target.name}")
            else:
                temp = target.with_suffix(".partial")
                shutil.copyfile(local, temp)
                temp.replace(target)
            stats = (
                pd.read_parquet(target)
                .groupby("feed_id")
                .score.agg(["size", "nunique", "min", "max"])
            )
            if not (
                (stats["min"] == 0)
                & (stats["max"] == stats["size"] - 1)
                & (stats["size"] == stats["nunique"])
            ).all():
                raise ValueError(f"Invalid rank permutation in {target.name}")
            results[key].update(
                file=target.name,
                test_rows=len(items),
                test_feeds=len(meta),
                strict_ordinal_ranks=True,
                sha256=checksum,
            )
            write_json(out / (key + ".json"), results[key])
    return results


if __name__ == "__main__":
    print(
        json.dumps(
            build(
                Path("/content/drive/MyDrive/avito_ml_2026"),
                Path("/content/avito_residual"),
            ),
            indent=2,
        )
    )
