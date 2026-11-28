"""Official binary NDCG with pessimistic ties, in original whole-feed groups."""

from itertools import pairwise

import numpy as np


def ndcg(scores, labels, offsets):
    scores, labels, offsets = map(np.asarray, (scores, labels, offsets))
    if (
        scores.ndim != 1
        or labels.shape != scores.shape
        or offsets.ndim != 1
        or offsets[0] != 0
        or offsets[-1] != len(scores)
        or np.any(np.diff(offsets) <= 0)
        or not np.isfinite(scores).all()
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError(
            "Expected finite flat scores, binary labels and complete feed offsets"
        )
    discount = 1 / np.log2(np.arange(int(np.diff(offsets).max()), dtype=np.float64) + 2)
    ideal = discount.cumsum()
    values = np.empty(len(offsets) - 1, dtype=np.float64)
    for i, (start, stop) in enumerate(pairwise(offsets)):
        y, s = labels[start:stop], scores[start:stop]
        positives = int(y.sum())
        order = np.lexsort((y, -s))
        values[i] = (
            float(y[order] @ discount[: stop - start]) / ideal[positives - 1]
            if positives
            else 1.0
        )
    return values


def normalized_labels(binary, offsets):
    binary = np.asarray(binary)
    if not np.isin(binary, (0, 1)).all():
        raise ValueError("Training labels must start as binary targets")
    sizes = np.diff(offsets)
    counts = np.add.reduceat(binary.astype(np.int64), offsets[:-1])
    if np.any((counts == 0) | (counts == sizes)):
        raise ValueError("Train selection must contain complete informative feeds only")
    result = binary.astype(np.float32) / np.repeat(counts, sizes).astype(np.float32)
    mass = np.add.reduceat(result.astype(np.float64), offsets[:-1])
    if not np.allclose(mass, 1.0, atol=1e-7, rtol=1e-7):
        raise ValueError("Each training feed must have target mass one")
    return result


def align_baseline(path, actual, metric="ndcg_original"):
    with np.load(path, allow_pickle=False) as archive:
        required = ("feed_id", "user_id", "candidate_count", "positive_count", metric)
        if any(key not in archive for key in required):
            raise ValueError(f"Baseline must contain {required}")
        baseline = {key: archive[key] for key in required}
    left = np.argsort(baseline["feed_id"], kind="stable")
    right = np.argsort(actual["feed_id"], kind="stable")
    if len(np.unique(baseline["feed_id"])) != len(left):
        raise ValueError("Duplicate feed IDs in baseline")
    for key in required[:-1]:
        if not np.array_equal(baseline[key][left], actual[key][right]):
            raise ValueError(f"Baseline differs from full validation in {key}")
    values = baseline[metric][left].astype(np.float64)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1 + 1e-10)):
        raise ValueError("Invalid binary NDCG baseline")
    aligned = np.empty_like(values)
    aligned[right] = values
    return aligned
