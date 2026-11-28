"""CPU-only temporal and matched-column checks; never import Torch/CatBoost."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
from metric import ndcg, normalized_labels
from pair_data import COMMON_NAMES, EXTRA_NAMES, atomic_json, extra_features

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from item_target_stats.contract import PositiveIndex, day_cutoffs


def timestamp(day, hour=12):
    return int(
        datetime(2026, 9, day, hour, tzinfo=ZoneInfo("Europe/Moscow")).timestamp()
    )


def toy_index(labels):
    ids = np.array([1, 3, 0, 1, 1, 2], dtype=np.int64)
    times = np.array(
        [
            timestamp(6, 9),
            timestamp(6, 15),
            timestamp(6, 18),
            timestamp(7, 0),
            timestamp(7, 12),
            timestamp(8, 12),
        ],
        dtype=np.int64,
    )
    known = ids > 0
    keys = (ids[known] << 32) + times[known]
    selected = known & (labels == 1)
    index = PositiveIndex.__new__(PositiveIndex)
    index.exposure = SimpleNamespace(keys=np.sort(keys))
    index.keys = np.sort((ids[selected] << 32) + times[selected])
    index.starts = np.array([timestamp(day, 0) for day in (6, 7, 8)], dtype=np.int64)
    days = np.searchsorted(index.starts, times, side="right") - 1
    index.prefix_n = np.r_[0, np.bincount(days, minlength=3).cumsum()]
    index.prefix_p = np.r_[
        0, np.bincount(days, weights=labels, minlength=3).astype(np.int64).cumsum()
    ]
    index.manifest = {
        "timestamp_min": int(times.min()),
        "timestamp_max": int(times.max()),
    }
    return index


def checks():
    labels = np.array([1, 0, 0, 0, 1, 1], dtype=np.int8)
    index = toy_index(labels)
    feed_times = np.array(
        [timestamp(6, 10), timestamp(7, 0), timestamp(7, 23), timestamp(8, 12)]
    )
    owners = np.repeat(np.arange(4), 3)
    ids = np.tile([1, 2, 0], 4)
    result = index.query(ids, feed_times, owners, "train")
    features = extra_features(result, owners)
    np.testing.assert_array_equal(
        result["feed_cutoff"],
        [timestamp(6, 0), timestamp(7, 0), timestamp(7, 0), timestamp(8, 0)],
    )
    np.testing.assert_array_equal(
        result["prior_count"].reshape(4, 3),
        [[0, 0, 0], [1, 0, 0], [1, 0, 0], [3, 0, 0]],
    )
    np.testing.assert_array_equal(
        result["prior_positive"].reshape(4, 3),
        [[0, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0]],
    )
    np.testing.assert_allclose(result["feed_global_mu"], [0, 1 / 3, 1 / 3, 2 / 5])
    np.testing.assert_array_equal(features[:3], 0)
    np.testing.assert_array_equal(features[3:6], features[6:9])
    np.testing.assert_array_equal(features[ids == 0, [0]], 0)
    if EXTRA_NAMES != [
        "past_day_logN",
        "past_day_seen",
        "past_global_prior_available",
        "past_day_logP",
        "past_day_logit_lift",
    ]:
        raise AssertionError("Control must contain availability, never P/lift")
    if len(COMMON_NAMES) != 31 or len((COMMON_NAMES + EXTRA_NAMES)[:34]) != 34:
        raise AssertionError("Common/control dimensions changed")
    changed = labels.copy()
    changed[4] = 0
    other = toy_index(changed).query(ids, feed_times, owners, "train")
    modified = extra_features(other, owners)
    np.testing.assert_array_equal(features[:9], modified[:9])
    np.testing.assert_array_equal(features[:, :3], modified[:, :3])
    if np.array_equal(features[9:, 3:], modified[9:, 3:]):
        raise AssertionError("Previous-day labels should change only treatment columns")
    frozen = index.query(
        np.array([1, 2, 0]),
        np.array([timestamp(9)]),
        np.zeros(3, dtype=np.int64),
        "val",
    )
    np.testing.assert_array_equal(frozen["prior_count"], [3, 1, 0])
    np.testing.assert_array_equal(frozen["prior_positive"], [2, 1, 0])
    try:
        index.query(np.array([1]), np.array([timestamp(8)]), np.array([0]), "val")
    except ValueError:
        pass
    else:
        raise AssertionError("Validation at training boundary was accepted")
    np.testing.assert_array_equal(
        day_cutoffs(np.array([timestamp(7, 0) - 1, timestamp(7, 0)])),
        [timestamp(6, 0), timestamp(7, 0)],
    )
    y = np.array([1, 0, 1, 0, 1, 0], dtype=np.int8)
    offsets = np.array([0, 3, 6])
    target = normalized_labels(y, offsets)
    np.testing.assert_allclose(np.add.reduceat(target, offsets[:-1]), 1)
    expected = np.array(
        [(1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3)), 1 / np.log2(4)]
    )
    np.testing.assert_allclose(ndcg(np.zeros(6), y, offsets), expected)
    return {
        "status": "passed",
        "checks": [
            "midnight strictly excludes current day",
            "same-day label mutation leaves all same-day features unchanged",
            "label mutation never changes control N/seen/availability",
            "past-day label change affects only P/lift",
            "unknown ID has zero item counts",
            "first day has no prior",
            "global mu includes unknown-ID exposures",
            "validation frozen train with temporal guard",
            "control34 treatment36 exact feature order",
            "normalized QuerySoftMax feed target mass1",
            "binary pessimistic-tie NDCG",
        ],
        "torch_imported": "torch" in sys.modules,
        "catboost_imported": "catboost" in sys.modules,
        "limitation": "Synthetic CPU contract checks only; no GPU/model training performed.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = checks()
    if args.output:
        atomic_json(args.output, report)
    print(json.dumps(report, indent=2))
