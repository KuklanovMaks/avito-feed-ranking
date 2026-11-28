"""Read-only common scalar tables and bounded strict-past feature appends."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

SOURCE_SHA = "b2a6bde7f96f6a7286371f525090e98604b4e512c6c32f696a3ef2da62b45535"
COMMON_NAMES = [
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "rank_f1",
    "rank_f2",
    "rank_f3",
    "rank_f4",
    "rank_f5",
    "user_item_cosine",
    "user_item_signed_logdot",
    "recent10_max_cosine",
    "candidate_category_share",
    "history_category_share",
    "history_category_last_log",
    "history_category_seen",
    "candidate_vector_valid",
    "candidate_id_known",
    "history_length_log",
    "candidate_count_log",
    "known_history_categories_log",
    "valid_history_vectors_log",
    "known_history_items_log",
    "valid_recent_vectors_log",
    "history_repeat_fraction",
    "user_vector_valid",
    "user_id_known",
    "hour_sin",
    "hour_cos",
    "candidate_category",
]
EXTRA_NAMES = [
    "past_day_logN",
    "past_day_seen",
    "past_global_prior_available",
    "past_day_logP",
    "past_day_logit_lift",
]
BLOCK_FEEDS = 2048


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def identity(directory):
    directory = Path(directory)
    return {
        name: {
            "bytes": (directory / name).stat().st_size,
            "sha256": sha(directory / name),
        }
        for name in (
            "manifest.json",
            "x.npy",
            "binary_y.npy",
            "item_id.npy",
            "groups.npz",
        )
    }


def load_table(directory):
    directory = Path(directory)
    with np.load(directory / "groups.npz", allow_pickle=False) as archive:
        groups = {key: archive[key] for key in archive.files}
    return {
        "x": np.load(directory / "x.npy", mmap_mode="r", allow_pickle=False),
        "y": np.load(directory / "binary_y.npy", mmap_mode="r", allow_pickle=False),
        "items": np.load(directory / "item_id.npy", mmap_mode="r", allow_pickle=False),
        "groups": groups,
        "manifest": json.loads((directory / "manifest.json").read_text()),
    }


def validate_table(table, directory, cache, split):
    from item_target_stats.contract import cache_arrays

    arrays, raw_manifest = cache_arrays(Path(cache) / split, split)
    manifest, groups = table["manifest"], table["groups"]
    specification = manifest["specification"]
    if (
        specification["schema"] != "catboost-whole-feed-scalars-v1"
        or specification["source_digest"] != SOURCE_SHA
        or specification["feature_names"] != COMMON_NAMES
        or specification["cache_fingerprint"] != raw_manifest["fingerprint"]
        or specification["exposure_index_sha256"] is not None
    ):
        raise ValueError(
            "Expected the original common31 scalar table and matching cache source"
        )
    for name, value in manifest["files"].items():
        path = (Path(directory) / name).resolve()
        if (
            path.parent != Path(directory).resolve()
            or path.stat().st_size != value["bytes"]
        ):
            raise ValueError(f"Scalar file missing/truncated: {name}")
        if "sha256" in value and sha(path) != value["sha256"]:
            raise ValueError(f"Scalar file hash changed: {name}")
    indices, offsets = groups["source_index"], groups["offsets"]
    raw_lengths = np.diff(arrays["candidate_offsets"])
    if split == "train":
        eligible = np.flatnonzero(
            (arrays["positives"] > 0) & (arrays["positives"] < raw_lengths)
        )
        expected = np.sort(
            eligible[np.random.default_rng(42).permutation(len(eligible))[:100_000]]
        )
        if len(indices) != 100_000:
            raise ValueError(
                "This matched diagnostic requires exactly the original 100000 train feeds"
            )
    else:
        expected = np.arange(raw_manifest["feeds"], dtype=np.int64)
        if len(indices) != 14423:
            raise ValueError(
                "This diagnostic requires the original full 14423-feed validation"
            )
    if not np.array_equal(indices, expected):
        raise ValueError("Scalar selection differs from the original common baseline")
    if (
        hashlib.sha256(indices.astype(np.int64).tobytes()).hexdigest()
        != specification["indices_sha256"]
    ):
        raise ValueError("Scalar source-index fingerprint differs")
    if len(np.unique(groups["feed_id"])) != len(indices):
        raise ValueError("Repeated feed IDs")
    for name in ("feed_id", "user_id", "timestamp"):
        np.testing.assert_array_equal(groups[name], arrays[name][indices])
    np.testing.assert_array_equal(
        groups["positive_count"], arrays["positives"][indices]
    )
    np.testing.assert_array_equal(groups["candidate_count"], raw_lengths[indices])
    np.testing.assert_array_equal(offsets, np.r_[0, np.cumsum(raw_lengths[indices])])
    rows = int(offsets[-1])
    if (
        table["x"].shape != (rows, 31)
        or table["x"].dtype != np.float32
        or table["y"].shape != (rows,)
        or table["y"].dtype != np.int8
        or table["items"].shape != (rows,)
        or table["items"].dtype != np.int32
        or manifest["rows"] != rows
        or manifest["feeds"] != len(indices)
    ):
        raise ValueError("Scalar shapes/dtypes/counts disagree")
    for start in range(0, len(indices), BLOCK_FEEDS):
        stop = min(start + BLOCK_FEEDS, len(indices))
        chosen = indices[start:stop]
        source_rows = np.concatenate(
            [
                np.arange(
                    arrays["candidate_offsets"][i], arrays["candidate_offsets"][i + 1]
                )
                for i in chosen
            ]
        )
        a, b = offsets[start], offsets[stop]
        np.testing.assert_array_equal(
            table["items"][a:b], arrays["item_id"][source_rows]
        )
        np.testing.assert_array_equal(table["y"][a:b], arrays["target"][source_rows])
        if (
            not np.isfinite(table["x"][a:b]).all()
            or not np.isin(table["y"][a:b], (0, 1)).all()
        ):
            raise ValueError("Scalar matrix or labels contain invalid values")
        category = table["x"][a:b, 30]
        if np.any((category < 0) | (category > 53) | (category != np.floor(category))):
            raise ValueError("Invalid categorical feature values")
    return raw_manifest


def extra_features(result, owners):
    """One query supplies both arms' identical completed-day denominator."""
    n, p = result["prior_count"], result["prior_positive"]
    available = result["feed_prior_available"][owners]
    features = np.column_stack(
        [np.log1p(n), n > 0, available, result["features"]]
    ).astype(np.float32)
    if (
        result["features"].shape != (len(n), 2)
        or features.shape != (len(n), 5)
        or np.any(p < 0)
        or np.any(p > n)
        or not np.isfinite(features).all()
    ):
        raise ValueError("Past-target query violates its bounded feature contract")
    np.testing.assert_allclose(features[:, 3], np.log1p(p), rtol=1e-6, atol=1e-7)
    return features


def append_features(table, index, split, destination, source_identity):
    destination = Path(destination)
    names = COMMON_NAMES + EXTRA_NAMES
    output = np.lib.format.open_memmap(
        destination, mode="w+", dtype=np.float32, shape=(len(table["y"]), len(names))
    )
    groups, offsets = table["groups"], table["groups"]["offsets"]
    known, seen, positives = 0, 0, 0
    for start in range(0, len(groups["feed_id"]), BLOCK_FEEDS):
        stop = min(start + BLOCK_FEEDS, len(groups["feed_id"]))
        a, b = offsets[start], offsets[stop]
        owners = np.repeat(
            np.arange(stop - start), groups["candidate_count"][start:stop]
        )
        result = index.query(
            table["items"][a:b], groups["timestamp"][start:stop], owners, split
        )
        features = extra_features(result, owners)
        output[a:b, :31], output[a:b, 31:] = table["x"][a:b], features
        known += int((table["items"][a:b] > 0).sum())
        seen += int((result["prior_count"] > 0).sum())
        positives += int((result["prior_positive"] > 0).sum())
    output.flush()
    del output
    return {
        "path": str(destination),
        "sha256": sha(destination),
        "feature_names": names,
        "source_table_identity": source_identity,
        "rows": len(table["y"]),
        "known_rows": known,
        "past_seen_rows": seen,
        "past_positive_rows": positives,
        "N_P_cutoff": "Same PositiveIndex.query call; train prior completed Moscow days, val frozen full train",
    }
