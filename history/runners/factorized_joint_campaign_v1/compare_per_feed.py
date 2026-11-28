"""Aligned macro-feed differences with paired user-cluster bootstrap; no model imports."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def load(path, metric):
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    for key in ("feed_id", "user_id", metric):
        if key not in arrays:
            raise ValueError(f"{path}: missing {key}")
    feeds = arrays["feed_id"]
    if feeds.ndim != 1 or not len(feeds) or len(np.unique(feeds)) != len(feeds):
        raise ValueError(
            f"{path}: feed IDs must be nonempty, unique and one-dimensional"
        )
    if any(value.ndim != 1 or len(value) != len(feeds) for value in arrays.values()):
        raise ValueError(f"{path}: expected one-dimensional per-feed arrays")
    for key in ("feed_id", "user_id"):
        if not np.issubdtype(arrays[key].dtype, np.integer) or (arrays[key] < 0).any():
            raise ValueError(f"{path}: {key} must contain nonnegative integers")
    values = arrays[metric]
    if not np.isfinite(values).all() or ((values < -1e-8) | (values > 1 + 1e-8)).any():
        raise ValueError(f"{path}: invalid NDCG values")
    order = np.argsort(feeds, kind="stable")
    return {key: value[order] for key, value in arrays.items()}


def cluster_interval(delta, users, repetitions, seed):
    known = users > 0
    known_users, inverse = np.unique(users[known], return_inverse=True)
    clusters = np.empty(len(users), dtype=np.int64)
    clusters[known] = inverse
    clusters[~known] = len(known_users) + np.arange((~known).sum())
    count = int(clusters.max()) + 1
    sums = np.bincount(clusters, weights=delta, minlength=count)
    sizes = np.bincount(clusters, minlength=count)
    if count < 2:
        return count, None
    rng = np.random.default_rng(seed)
    boot = np.empty(repetitions)
    # Resample clusters, then weight their included feeds; do not average user means.
    for start in range(0, repetitions, 32):
        end = min(start + 32, repetitions)
        indices = rng.integers(0, count, size=(end - start, count))
        boot[start:end] = sums[indices].sum(1) / sizes[indices].sum(1)
    return count, np.quantile(boot, [0.025, 0.975]).tolist()


def summary(a, b, selected):
    count = int(selected.sum())
    if not count:
        return {"feeds": 0}
    difference = b[selected] - a[selected]
    return {
        "feeds": count,
        "a_ndcg": float(a[selected].mean()),
        "b_ndcg": float(b[selected].mean()),
        "delta_b_minus_a": float(difference.mean()),
        "positive_differences": int((difference > 0).sum()),
        "negative_differences": int((difference < 0).sum()),
    }


def segments(metadata, a, b):
    groups = {}
    if "history_length" in metadata:
        h = metadata["history_length"]
        groups.update(
            {
                "H0": h == 0,
                "H1": h == 1,
                "H2_10": (h >= 2) & (h <= 10),
                "H11_50": (h >= 11) & (h <= 50),
                "H51_plus": h > 50,
            }
        )
    if "candidate_count" in metadata:
        m = metadata["candidate_count"]
        groups.update(
            {
                "M1_50": m <= 50,
                "M51_100": (m > 50) & (m <= 100),
                "M101_200": (m > 100) & (m <= 200),
                "M201_plus": m > 200,
            }
        )
    if "timestamp" in metadata:
        timestamps = metadata["timestamp"]
        if not np.issubdtype(timestamps.dtype, np.integer):
            raise ValueError("timestamp must be Unix seconds stored as integers")
        days = timestamps.astype("datetime64[s]").astype("datetime64[D]")
        groups.update({"UTC_" + str(day): days == day for day in np.unique(days)})
    return {name: summary(a, b, selected) for name, selected in groups.items()}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--metric-a", default="ndcg_original")
    parser.add_argument("--metric-b", default="ndcg_original")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap < 200:
        parser.error("Use at least 200 bootstrap repetitions")
    left, right = load(args.a, args.metric_a), load(args.b, args.metric_b)
    if not np.array_equal(left["feed_id"], right["feed_id"]):
        raise ValueError(
            "Feed sets differ; no implicit intersection or dropped feeds is allowed"
        )
    metadata = dict(left)
    for key in (
        "user_id",
        "history_length",
        "candidate_count",
        "positive_count",
        "timestamp",
    ):
        if key in left and key in right and not np.array_equal(left[key], right[key]):
            raise ValueError(f"Aligned feed metadata differ: {key}")
        if key in right:
            metadata[key] = right[key]
    a, b = (
        left[args.metric_a].astype(np.float64),
        right[args.metric_b].astype(np.float64),
    )
    count, interval = cluster_interval(
        b - a, metadata["user_id"], args.bootstrap, args.seed
    )
    report = {
        "a": {"path": str(args.a), "sha256": sha256(args.a), "metric": args.metric_a},
        "b": {"path": str(args.b), "sha256": sha256(args.b), "metric": args.metric_b},
        "overall": summary(a, b, np.ones(len(a), dtype=bool)),
        "paired_user_cluster_percentile_ci95": interval,
        "clusters": count,
        "unknown_user_feeds": int((metadata["user_id"] == 0).sum()),
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "descriptive_segments": segments(metadata, a, b),
        "day_segments_available": "timestamp" in metadata,
        "note": "B minus A, macro average over all aligned feeds. Known users cluster together; "
        "each user_id=0 feed is a separate cluster. No last-feed filtering. "
        "Cluster independence is an assumption. Interval is conditional on supplied "
        "checkpoints and this validation population, not corrected for repeated model selection "
        "or training-seed variation. Segments are descriptive only.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, args.output)
    print(
        json.dumps({"overall": report["overall"], "ci95": interval, "clusters": count})
    )


if __name__ == "__main__":
    main()
