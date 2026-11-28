"""Analytic temporal/label-leakage tests and optional frozen Torch metric parity."""

import argparse
import importlib.util
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from contract import (
    ALPHA,
    PositiveIndex,
    calendar_boundaries,
    day_cutoffs,
    posterior_features,
    prior_counts,
)
from probe import ranking_metrics


def checks(source=None):
    # 2026-09-06 00:00 Moscow equals 2026-09-05 21:00 UTC.
    from datetime import datetime
    from zoneinfo import ZoneInfo

    boundary = int(datetime(2026, 9, 6, tzinfo=ZoneInfo("Europe/Moscow")).timestamp())
    times = np.array(
        [boundary - 1, boundary, boundary + 1, boundary + 86399, boundary + 86400]
    )
    np.testing.assert_array_equal(
        day_cutoffs(times),
        [boundary - 86400, boundary, boundary, boundary, boundary + 86400],
    )
    days, labels = calendar_boundaries(times.min(), times.max())
    if len(labels) != 3 or days[1] != boundary:
        raise AssertionError("Moscow calendar boundaries differ")
    ids = np.array([1, 1, 1, 1, 2, 0], dtype=np.int64)
    event_times = np.array(
        [boundary - 1, boundary, boundary, boundary + 1, boundary - 2, boundary - 1]
    )
    known = ids > 0
    exposures = np.sort((ids[known] << 32) + event_times[known])
    target = np.array([1, 1, 0, 0, 0, 1])
    positives = np.sort(
        (ids[known & (target == 1)] << 32) + event_times[known & (target == 1)]
    )
    query_ids = np.array([1, 1, 1, 2, 0, 3])
    cutoffs = np.array(
        [boundary - 86400, boundary, boundary + 86400, boundary, boundary, boundary]
    )
    n, p = (
        prior_counts(exposures, query_ids, cutoffs),
        prior_counts(positives, query_ids, cutoffs),
    )
    np.testing.assert_array_equal(n, [0, 1, 4, 1, 0, 0])
    np.testing.assert_array_equal(p, [0, 1, 2, 0, 0, 0])
    # Changing a same-day or future target cannot affect the previous-day query.
    toggled = target.copy()
    toggled[event_times >= boundary] = 1 - toggled[event_times >= boundary]
    changed = np.sort(
        (ids[known & (toggled == 1)] << 32) + event_times[known & (toggled == 1)]
    )
    np.testing.assert_array_equal(
        prior_counts(positives, [1], [boundary]), prior_counts(changed, [1], [boundary])
    )
    features, mu, available = posterior_features(
        n, p, [0, 100, 100, 100, 100, 100], [0, 10, 10, 10, 10, 10]
    )
    np.testing.assert_array_equal(features[0], [0, 0])
    if available[0] or mu[0] != 0 or not np.isfinite(features).all():
        raise AssertionError(
            "First day must use unavailable prior and zero placeholders"
        )
    expected = (1 + ALPHA * 0.1) / (1 + ALPHA)
    np.testing.assert_allclose(
        features[1, 1], np.log(expected / (1 - expected)) - np.log(0.1 / 0.9), rtol=1e-6
    )
    np.testing.assert_array_equal(features[4:], np.zeros((2, 2)))
    index = PositiveIndex.__new__(PositiveIndex)
    index.manifest = {"timestamp_min": boundary - 2, "timestamp_max": boundary + 1}
    index.exposure = SimpleNamespace(keys=exposures)
    index.keys = positives
    index.starts = np.array([boundary - 86400, boundary])
    index.prefix_n, index.prefix_p = np.array([0, 3, 6]), np.array([0, 2, 3])
    first = index.query([1], [boundary - 1], [0], "train")
    current = index.query([1], [boundary + 1], [0], "train")
    frozen = index.query([1], [boundary + 10], [0], "val")
    np.testing.assert_array_equal(first["features"], [[0, 0]])
    np.testing.assert_array_equal(first["feed_prior_available"], [False])
    np.testing.assert_array_equal(current["prior_count"], [1])
    np.testing.assert_array_equal(current["prior_positive"], [1])
    np.testing.assert_array_equal(current["feed_global_mu"], [2 / 3])
    np.testing.assert_array_equal(frozen["prior_count"], [4])
    np.testing.assert_array_equal(frozen["prior_positive"], [2])
    np.testing.assert_array_equal(frozen["feed_global_mu"], [0.5])
    np.testing.assert_array_equal(frozen["feed_cutoff"], [boundary + 2])
    scores = np.array([3.0, 3.0, 1.0, 1.0])
    y = np.array([1, 0, 1, 0])
    metric = ranking_metrics(scores, y, [0, 4])
    discount = 1 / np.log2(np.arange(4) + 2)
    possibilities = [
        np.r_[a, b]
        for a in itertools.permutations([1, 0])
        for b in itertools.permutations([1, 0])
    ]
    expected_tie = np.mean([v @ discount / discount[:2].sum() for v in possibilities])
    np.testing.assert_allclose(
        metric["expected_ties_diagnostic"], expected_tie, atol=1e-15
    )
    np.testing.assert_allclose(
        metric["official"], (discount[1] + discount[3]) / discount[:2].sum(), atol=1e-15
    )
    reverse = np.array([3, 2, 1, 0])
    for key, value in metric.items():
        np.testing.assert_array_equal(
            value, ranking_metrics(scores[reverse], y[reverse], [0, 4])[key]
        )
    result = {
        "moscow_midnight_boundaries": True,
        "same_day_and_future_label_invariance": True,
        "strict_cutoff_duplicate_timestamp_unknown_id": True,
        "first_day_no_invented_prior": True,
        "alpha100_formula": True,
        "expected_ties_exact_enumeration": True,
        "pessimistic_ties": True,
        "candidate_permutation_invariance": True,
    }
    result["integrated_query_first_day_completed_day_frozen_partial_day"] = True
    if source is not None:
        import torch

        spec = importlib.util.spec_from_file_location(
            "frozen_official_objectives", Path(source) / "avito_ranker/objectives.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        rng = np.random.default_rng(42)
        lengths = rng.integers(1, 80, size=100)
        s, binary = (
            rng.integers(-3, 4, size=(100, 79)).astype(np.float64),
            rng.integers(0, 2, size=(100, 79), dtype=np.int8),
        )
        mask = np.arange(79)[None] < lengths[:, None]
        actual = ranking_metrics(s[mask], binary[mask], np.r_[0, np.cumsum(lengths)])[
            "official"
        ]
        official = module.ndcg_per_feed(
            torch.from_numpy(s), torch.from_numpy(binary), torch.from_numpy(mask)
        ).numpy()
        np.testing.assert_allclose(actual, official, rtol=2e-15, atol=2e-15)
        result["frozen_torch_official_max_abs"] = float(
            np.max(np.abs(actual - official))
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = checks(args.source)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
