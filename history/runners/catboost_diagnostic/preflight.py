"""Tiny deterministic checks; --official also checks the frozen PyTorch metric."""

import argparse
import json
import sys
import tempfile
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from metric import align_baseline, ndcg, normalized_labels


def checks(source=None):
    from run import digest, stage_indices, validate_baseline_report

    dataset = SimpleNamespace(eligible=np.arange(0, 2000, 2))
    small, large = stage_indices(dataset, 50), stage_indices(dataset, 500)
    np.testing.assert_array_equal(small, stage_indices(dataset, 50))
    if len(np.unique(large)) != 500 or not np.isin(small, large).all():
        raise AssertionError("Whole-feed subsets are not unique and nested")
    scores = np.array([1, 1, 0, 3, 3, 2, 1, 1, 0], dtype=np.float64)
    labels = np.array([1, 0, 0, 0, 0, 1, 1, 0, 1], dtype=np.int8)
    offsets = np.array([0, 3, 5, 9], dtype=np.int64)
    values = ndcg(scores, labels, offsets)
    np.testing.assert_allclose(values[:2], [1 / np.log2(3), 1])
    reverse = np.concatenate(
        [np.arange(b - 1, a - 1, -1) for a, b in pairwise(offsets)]
    )
    np.testing.assert_array_equal(
        values, ndcg(scores[reverse], labels[reverse], offsets)
    )
    train_labels = np.array([1, 0, 0, 1, 1, 0], dtype=np.int8)
    train_offsets = np.array([0, 3, 6])
    normalized = normalized_labels(train_labels, train_offsets)
    np.testing.assert_array_equal(train_labels, [1, 0, 0, 1, 1, 0])
    np.testing.assert_allclose(normalized, [1, 0, 0, 0.5, 0.5, 0])
    caught = False
    try:
        normalized_labels(np.array([1, 1, 0]), np.array([0, 2, 3]))
    except ValueError:
        caught = True
    if not caught:
        raise AssertionError("Broken group boundaries were not rejected")
    metadata = {
        "feed_id": np.array([10, 20]),
        "user_id": np.array([4, 5]),
        "candidate_count": np.array([3, 4]),
        "positive_count": np.array([1, 2]),
    }
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "baseline.npz"
        np.savez(
            path, **{k: v[::-1] for k, v in metadata.items()}, ndcg_original=[0.7, 0.2]
        )
        np.testing.assert_array_equal(align_baseline(path, metadata), [0.2, 0.7])
        bad = {**metadata, "candidate_count": np.array([4, 3])}
        caught = False
        try:
            align_baseline(path, bad)
        except ValueError:
            caught = True
        if not caught:
            raise AssertionError("Mismatched feed metadata were accepted")
        report_path = Path(directory) / "baseline.json"
        common = {"val_manifest": [{"fingerprint": "validation-fingerprint"}]}
        identity = {"sha256": digest(path)}
        schemas = [
            {**common, "per_feed_arrays": {"file": path.name, **identity}},
            {**common, "artifacts": {path.name: {"path": str(path), **identity}}},
        ]
        for report in schemas:
            report_path.write_text(json.dumps(report), encoding="utf-8")
            validate_baseline_report(path, report_path, ["validation-fingerprint"])
        failures = [
            {**common, "per_feed_arrays": {"file": "other.npz", **identity}},
            {**common, "artifacts": {"other.npz": identity}},
            {**common, "artifacts": {path.name: {"sha256": "wrong-hash"}}},
            {**schemas[1], "val_manifest": [{"fingerprint": "wrong-source"}]},
        ]
        for report in failures:
            report_path.write_text(json.dumps(report), encoding="utf-8")
            caught = False
            try:
                validate_baseline_report(path, report_path, ["validation-fingerprint"])
            except ValueError:
                caught = True
            if not caught:
                raise AssertionError("Invalid baseline report identity was accepted")
    result = {
        "binary_labels_unchanged": True,
        "equal_feed_target_mass": True,
        "broken_group_rejected": True,
        "pessimistic_ties": True,
        "candidate_permutation_invariance": True,
        "baseline_reordering_aligned": True,
        "baseline_metadata_mismatch_rejected": True,
        "nested_deterministic_whole_feed_selection": True,
        "both_baseline_report_schemas": True,
        "baseline_report_wrong_file_hash_source_rejected": True,
    }
    if source is not None:
        sys.path.insert(0, str(source))
        import torch

        from avito_ranker.objectives import ndcg_per_feed

        rng = np.random.default_rng(42)
        lengths = rng.integers(1, 80, size=100)
        s = rng.integers(-3, 4, size=(100, 79)).astype(np.float64)
        y = rng.integers(0, 2, size=(100, 79), dtype=np.int8)
        mask = np.arange(79)[None] < lengths[:, None]
        expected = ndcg_per_feed(
            torch.from_numpy(s), torch.from_numpy(y), torch.from_numpy(mask)
        )
        observed = ndcg(s[mask], y[mask], np.r_[0, np.cumsum(lengths)])
        np.testing.assert_allclose(observed, expected.numpy(), atol=2e-15, rtol=2e-15)
        result["official_torch_equivalence_max_abs"] = float(
            np.max(np.abs(observed - expected.numpy()))
        )
        from features import event_fractions, feature_names, scalar_matrix

        toy = {
            "history_category": torch.tensor([[1, 2, 0, 1], [0, 0, 0, 0]]),
            "history_mask": torch.tensor([[True] * 4, [False] * 4]),
            "history_type": torch.tensor([[2, 3, 9, 2], [0] * 4]),
            "history_source": torch.tensor([[0, 5, 0, 7], [0] * 4]),
            "candidate_category": torch.tensor([[1, 2, 0, 3], [1, 0, 3, 0]]),
            "candidate_mask": torch.tensor([[True] * 4, [True, True, True, False]]),
            "candidate_numeric": torch.arange(152).reshape(2, 4, 19).float(),
            "shared_numeric": torch.zeros(2, 11),
            "candidate_log_norm": torch.zeros(2, 4),
            "user_log_norm": torch.zeros(2),
            "candidate_exposure": torch.zeros(2, 4, 3),
        }
        fractions = event_fractions(toy)
        expected_fractions = np.zeros((7, 42))
        expected_fractions[0, [2, 11, 18]] = [1, 0.5, 0.5]
        expected_fractions[1, [3, 16]] = 1
        np.testing.assert_array_equal(fractions, expected_fractions)
        matrix = scalar_matrix(toy, "full", True)
        if matrix.shape != (7, 80) or len(feature_names("common", False)) != 31:
            raise AssertionError("Unexpected scalar column count/order")
        np.testing.assert_array_equal(matrix[:, 31:73], fractions)
        permutation = torch.tensor([2, 0, 1, 3])
        permuted = {
            key: value[:, permutation] if key.startswith("candidate_") else value
            for key, value in toy.items()
        }
        expected_order = [2, 0, 1, 3, 6, 4, 5]
        np.testing.assert_array_equal(
            scalar_matrix(permuted, "full", True), matrix[expected_order]
        )
        toy["candidate_numeric"][1, 3] = torch.nan
        np.testing.assert_array_equal(scalar_matrix(toy, "full", True), matrix)
        result.update(
            event_fraction_semantics=True,
            h0_unknown_category_padding=True,
            full_feature_order_80=True,
            scalar_candidate_permutation=True,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = checks(args.official)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
