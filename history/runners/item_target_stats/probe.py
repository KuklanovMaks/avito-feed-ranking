"""Standalone past-count diagnostics; no model fit and no incremental-gain claim."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
from contract import (
    ALPHA,
    TIMEZONE,
    PositiveIndex,
    atomic_json,
    cache_arrays,
    check_deadline,
    load_exposure,
    sha256,
)


def ranking_metrics(scores, labels, offsets):
    scores, labels = np.asarray(scores), np.asarray(labels)
    if not np.isfinite(scores).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Ranking requires finite scores and original binary labels")
    lengths = np.diff(offsets)
    if (
        offsets[0] != 0
        or offsets[-1] != len(labels)
        or len(scores) != len(labels)
        or np.any(lengths <= 0)
    ):
        raise ValueError("Metric offsets must cover every original candidate")
    discounts = 1 / np.log2(np.arange(int(lengths.max()), dtype=np.float64) + 2)
    ideals = discounts.cumsum()
    official, expected, random = (np.empty(len(lengths)) for _ in range(3))
    for row, (start, size) in enumerate(zip(offsets[:-1], lengths)):
        y, s = labels[start : start + size], scores[start : start + size]
        positives = int(y.sum())
        if not positives:
            official[row] = expected[row] = random[row] = 1
            continue
        order = np.lexsort((y, -s))
        ranked_y, ranked_s = y[order], s[order]
        ideal = ideals[positives - 1]
        official[row] = ranked_y @ discounts[:size] / ideal
        starts = np.r_[0, np.flatnonzero(ranked_s[1:] != ranked_s[:-1]) + 1]
        sizes = np.diff(np.r_[starts, size])
        positive_mass = np.add.reduceat(ranked_y.astype(np.int64), starts) / sizes
        expected[row] = (
            positive_mass @ np.add.reduceat(discounts[:size], starts) / ideal
        )
        random[row] = (positives / size) * discounts[:size].sum() / ideal
    return {
        "official": official,
        "expected_ties_diagnostic": expected,
        "expected_random": random,
    }


def collect(arrays, indices, index, mode, deadline):
    original = arrays["candidate_offsets"]
    sizes = np.diff(original)[indices]
    offsets = np.r_[0, np.cumsum(sizes)].astype(np.int64)
    rows = int(offsets[-1])
    output = {
        "features": np.empty((rows, 2), dtype=np.float32),
        "prior_count": np.empty(rows, dtype=np.int64),
        "prior_positive": np.empty(rows, dtype=np.int64),
        "item_id": np.empty(rows, dtype=np.int32),
        "feed_cutoff": np.empty(len(indices), dtype=np.int64),
        "feed_global_mu": np.empty(len(indices), dtype=np.float64),
        "feed_prior_available": np.empty(len(indices), dtype=bool),
        "source_index": indices,
        "offsets": offsets,
        "candidate_count": sizes,
        "feature_names": np.array(
            ["prior_positive_log1p", "posterior_global_logit_lift"]
        ),
    }
    labels = np.empty(rows, dtype=np.int8)
    for name in ("feed_id", "user_id", "timestamp", "positives"):
        output[name] = np.asarray(arrays[name][indices]).copy()
    for start in range(0, len(indices), 128):
        check_deadline(deadline)
        selected = indices[start : start + 128]
        lengths = sizes[start : start + len(selected)]
        if lengths.sum() > 1_000_000:
            raise MemoryError(
                "Probe batch exceeds 1M candidates; reduce its feed packing"
            )
        ids = np.concatenate(
            [arrays["item_id"][original[i] : original[i + 1]] for i in selected]
        )
        y = np.concatenate(
            [arrays["target"][original[i] : original[i + 1]] for i in selected]
        )
        owners = np.repeat(np.arange(len(selected)), lengths)
        values = index.query(ids, arrays["timestamp"][selected], owners, mode)
        a, z = offsets[start], offsets[start + len(selected)]
        for name in ("features", "prior_count", "prior_positive"):
            output[name][a:z] = values[name]
        output["item_id"][a:z], labels[a:z] = ids, y
        for name in ("feed_cutoff", "feed_global_mu", "feed_prior_available"):
            output[name][start : start + len(selected)] = values[name]
        np.testing.assert_array_equal(
            np.add.reduceat(y.astype(np.int64), np.r_[0, np.cumsum(lengths)[:-1]]),
            arrays["positives"][selected],
        )
    if len(np.unique(output["feed_id"])) != len(indices):
        raise ValueError("Probe feeds must have unique IDs")
    return output, labels


def summarize(output, labels):
    n, p = output["prior_count"], output["prior_positive"]
    offsets = output["offsets"]
    signals = {
        "past_exposures_N": n,
        "past_positives_P": p,
        "posterior_logit_lift": output["features"][:, 1],
    }
    metrics = {
        name: ranking_metrics(score, labels, offsets) for name, score in signals.items()
    }
    positive_feeds = np.add.reduceat((p > 0).astype(np.int64), offsets[:-1]) > 0
    seen_fraction = np.add.reduceat((n > 0).astype(np.int64), offsets[:-1]) / np.diff(
        offsets
    )
    selections = {
        "all": np.ones(len(offsets) - 1, dtype=bool),
        "has_past_positive_candidate": positive_feeds,
        "no_past_positive_candidate": ~positive_feeds,
        "seen_fraction_lt_25pct": seen_fraction < 0.25,
        "seen_fraction_25_to_75pct": (seen_fraction >= 0.25) & (seen_fraction < 0.75),
        "seen_fraction_ge_75pct": seen_fraction >= 0.75,
        "no_observed_global_prior": ~output["feed_prior_available"],
    }
    report = {
        "feeds": len(offsets) - 1,
        "candidates": len(n),
        "seen_candidate_fraction": float((n > 0).mean()),
        "past_positive_candidate_fraction": float((p > 0).mean()),
        "feeds_with_past_positive_candidate_fraction": float(positive_feeds.mean()),
        "observed_global_prior_feeds": int(output["feed_prior_available"].sum()),
        "counts": {
            name: dict(
                zip(
                    ("min", "p50", "p90", "p99", "max"),
                    map(float, np.quantile(values, [0, 0.5, 0.9, 0.99, 1])),
                )
            )
            for name, values in (("N", n), ("P", p))
        },
        "segments": {},
    }
    for name, selected in selections.items():
        report["segments"][name] = {"feeds": int(selected.sum())}
        if selected.any():
            report["segments"][name]["ranking"] = {
                signal: {
                    key: float(values[selected].mean())
                    for key, values in result.items()
                }
                for signal, result in metrics.items()
            }
    return report, metrics


def save_outputs(path, output, metrics, index, cache_manifest_sha):
    arrays = dict(output)
    for name, result in metrics.items():
        for metric, values in result.items():
            arrays[f"ndcg_{name}_{metric}"] = values
    arrays.update(
        index_manifest_sha256=np.array(index.manifest_sha256),
        cache_manifest_sha256=np.array(cache_manifest_sha),
    )
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def main(args):
    from preflight import checks

    started = time.monotonic()
    deadline = started + args.budget_minutes * 60
    npz_path = args.output.with_suffix(".npz")
    if args.output.exists() or npz_path.exists():
        raise FileExistsError("Probe reports are immutable; choose new output paths")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    validations = checks(args.source)
    train, train_manifest = cache_arrays(args.cache / "train", "train")
    val, val_manifest = cache_arrays(args.cache / "val", "val")
    exposure = load_exposure(args.source, args.exposure_index, args.cache / "train")
    index = PositiveIndex(args.index, exposure, args.cache / "train")
    check_deadline(deadline)
    full_indices = np.arange(len(val["feed_id"]), dtype=np.int64)
    output, labels = collect(val, full_indices, index, "val", deadline)
    report, metrics = summarize(output, labels)
    validation_manifest_sha = sha256(args.cache / "val/manifest.json")
    save_outputs(npz_path, output, metrics, index, validation_manifest_sha)
    if args.count_audit:
        audit = json.loads(args.count_audit.read_text())
        if (
            audit["provenance"]["train"]["fingerprint"] != train_manifest["fingerprint"]
            or audit["provenance"]["val"]["fingerprint"] != val_manifest["fingerprint"]
        ):
            raise ValueError("Independent exposure audit uses other source splits")
        expected = audit["val"]["prior_exposure_ranking"][
            "full_ndcg_prior_candidate_exposure"
        ]
        np.testing.assert_allclose(
            metrics["past_exposures_N"]["official"].mean(), expected, atol=1e-12, rtol=0
        )
        validations["independent_full_val_N_metric_matches"] = True
    final = {
        "status": "complete_validation",
        "alpha": ALPHA,
        "timezone": TIMEZONE,
        "validation": report,
        "checks": validations,
        "index_manifest_sha256": index.manifest_sha256,
        "exposure_manifest_sha256": exposure.manifest_sha256,
        "source_fingerprints": {
            "train": train_manifest["fingerprint"],
            "val": val_manifest["fingerprint"],
        },
        "validation_manifest_sha256": validation_manifest_sha,
        "features": {
            "path": str(npz_path),
            "sha256": sha256(npz_path),
            "alignment": "All original validation feeds and candidates; feed_id/item_id/offsets/source_index retained. Binary targets are not saved as features.",
        },
        "train_sample": {"status": "not_requested"},
        "note": "Standalone scores only; this does not measure incremental neural or CatBoost gain. "
        "Official pessimistic-tie NDCG is separate from expected-tie/random diagnostics. "
        "Counts describe outcomes under historical exposure and position policies, not causal attractiveness. "
        "Unavailable first-day global prior has flag=false and zero feature placeholders; no invented .5 prior. "
        "Label-arrival timestamps are unavailable: earlier completed feed days do not establish when each outcome became observable online.",
    }
    atomic_json(args.output, final)
    if args.train_sample:
        try:
            if deadline - time.monotonic() < 60:
                raise TimeoutError(
                    "Reserve remaining time for already completed validation outputs"
                )
            selected = np.sort(
                np.random.default_rng(42).choice(
                    len(train["feed_id"]),
                    min(args.train_sample, len(train["feed_id"])),
                    replace=False,
                )
            )
            sampled, train_labels = collect(train, selected, index, "train", deadline)
            train_report, _ = summarize(sampled, train_labels)
            final["train_sample"] = {
                "status": "complete",
                "seed": 42,
                "sampling": "Uniform whole feeds from all train",
                **train_report,
            }
        except TimeoutError as error:
            final["train_sample"] = {
                "status": "skipped_time_budget",
                "reason": str(error),
            }
    if (
        sha256(args.index / "manifest.json") != index.manifest_sha256
        or sha256(args.exposure_index / "manifest.json") != exposure.manifest_sha256
    ):
        raise ValueError("An index manifest changed during the probe")
    final["elapsed_seconds"] = time.monotonic() - started
    atomic_json(args.output, final)
    if args.mirror_dir:
        args.mirror_dir.mkdir(parents=True, exist_ok=True)
        for path in (args.output, npz_path):
            destination = args.mirror_dir / path.name
            if destination.exists():
                raise FileExistsError(
                    f"Refusing to replace existing mirrored report: {destination}"
                )
            temporary = destination.with_name(destination.name + ".tmp")
            shutil.copy2(path, temporary)
            os.replace(temporary, destination)
    print(
        json.dumps(
            {
                "validation": report["segments"]["all"],
                "elapsed_seconds": final["elapsed_seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("/content/avito_ranker_unified_signals_src")
    )
    parser.add_argument(
        "--cache", type=Path, default=Path("/content/avito_ranker_cache_v2")
    )
    parser.add_argument("--exposure-index", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mirror-dir", type=Path)
    parser.add_argument("--count-audit", type=Path)
    parser.add_argument("--train-sample", type=int, default=30_000)
    parser.add_argument("--budget-minutes", type=float, default=20)
    args = parser.parse_args()
    if (
        args.output.suffix != ".json"
        or not 0 <= args.train_sample <= 30_000
        or not 0 < args.budget_minutes < float("inf")
    ):
        parser.error(
            "Use a .json output, 0..30000 train feeds and positive finite time budget"
        )
    main(args)
