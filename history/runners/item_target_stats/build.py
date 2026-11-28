"""Build only positive-event keys; reuse the frozen target-free exposure index."""

import argparse
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
from contract import (
    ALPHA,
    SCHEMA,
    SOURCE_SHA256,
    TIMEZONE,
    atomic_json,
    cache_arrays,
    calendar_boundaries,
    check_deadline,
    input_identity,
    load_exposure,
    sha256,
)


def build(args):
    started = time.monotonic()
    deadline = started + args.budget_minutes * 60
    if args.output.exists():
        raise FileExistsError(
            "Positive indices are immutable; choose a new output directory"
        )
    arrays, cache_manifest = cache_arrays(args.train_cache, "train")
    identity = input_identity(args.train_cache)
    exposure = load_exposure(args.source, args.exposure_index, args.train_cache)
    check_deadline(deadline)
    times, offsets = arrays["timestamp"], arrays["candidate_offsets"]
    minimum, maximum = int(times.min()), int(times.max())
    boundaries, days = calendar_boundaries(minimum, maximum)
    feed_days = np.searchsorted(boundaries, times, side="right") - 1
    daily_n, daily_p = (
        np.zeros(len(days), dtype=np.int64),
        np.zeros(len(days), dtype=np.int64),
    )
    np.add.at(daily_n, feed_days, np.diff(offsets))
    measured_positives = np.zeros(len(times), dtype=np.int32)
    expected_positives = int(arrays["positives"].sum(dtype=np.int64))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.output.parent).free < expected_positives * 8 + 1024**3:
        raise OSError("Insufficient disk for positive keys and 1 GiB reserve")
    staging = args.output.with_name(args.output.name + ".building-" + uuid.uuid4().hex)
    staging.mkdir()
    key_path = staging / "positive_keys.bin"
    known_count = positive_known = positive_all = 0
    rows = int(offsets[-1])
    with key_path.open("wb") as stream:
        for start in range(0, rows, args.block_rows):
            check_deadline(deadline)
            stop = min(start + args.block_rows, rows)
            ids, labels = arrays["item_id"][start:stop], arrays["target"][start:stop]
            if np.any(ids < 0) or not np.isin(labels, (0, 1)).all():
                raise ValueError("Source item IDs or binary labels are invalid")
            known_count += int(np.count_nonzero(ids > 0))
            selected = np.flatnonzero(labels == 1)
            positive_all += len(selected)
            owners = np.searchsorted(offsets[1:], selected + start, side="right")
            np.add.at(measured_positives, owners, 1)
            np.add.at(daily_p, feed_days[owners], 1)
            known = ids[selected] > 0
            values = (ids[selected[known]].astype(np.int64) << 32) + times[
                owners[known]
            ].astype(np.int64)
            stream.write(values.tobytes())
            positive_known += len(values)
            if start // args.block_rows % 20 == 0 or stop == rows:
                print(
                    json.dumps(
                        {
                            "phase": "scan",
                            "rows": stop,
                            "total_rows": rows,
                            "positive_keys": positive_known,
                        }
                    ),
                    flush=True,
                )
    np.testing.assert_array_equal(measured_positives, arrays["positives"])
    if known_count != exposure.manifest["count"] or positive_all != expected_positives:
        raise ValueError("Exposure denominator or positive totals differ from source")
    check_deadline(deadline)
    if positive_known:
        keys = np.memmap(key_path, mode="r+", dtype="int64", shape=(positive_known,))
        keys.sort(kind="quicksort")
        keys.flush()
        del keys
    np.savez(
        staging / "daily_global.npz",
        day_starts=boundaries[:-1],
        day_ends=boundaries[1:],
        day_labels=days,
        count=daily_n,
        positive=daily_p,
    )
    check_deadline(deadline)
    if input_identity(args.train_cache) != identity:
        raise ValueError("Source data changed while building the positive index")
    if sha256(args.exposure_index / "manifest.json") != exposure.manifest_sha256:
        raise ValueError("Exposure index changed while building")
    manifest = {
        "schema": SCHEMA,
        "alpha": ALPHA,
        "timezone": TIMEZONE,
        "source_sha256": SOURCE_SHA256,
        "source_cache_fingerprint": cache_manifest["fingerprint"],
        "source_cache_identity": identity,
        "exposure_manifest_sha256": exposure.manifest_sha256,
        "exposure_keys_sha256": exposure.manifest["sha256"],
        "timestamp_min": minimum,
        "timestamp_max": maximum,
        "candidate_occurrences": rows,
        "known_occurrences": known_count,
        "positive_all_occurrences": positive_all,
        "positive_known_occurrences": positive_known,
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in (key_path, staging / "daily_global.npz")
        },
        "helpers": {
            path.name: sha256(path) for path in Path(__file__).parent.glob("*.py")
        },
        "semantics": "Train features use only earlier completed Europe/Moscow days for both N and P. "
        "Val uses the frozen full train snapshot, requires all val timestamps > train maximum. "
        "Global mu uses source candidate exposures including unknown IDs; item counts exclude ID0. "
        "No same-day/current label, validation label, category prior or propensity correction. "
        "Label-arrival timestamps are unavailable: this is earlier-feed-label encoding, not a proven online as-of simulation.",
        "block_rows": args.block_rows,
        "elapsed_seconds": time.monotonic() - started,
    }
    atomic_json(staging / "manifest.json", manifest)
    if args.output.exists():
        raise FileExistsError("Output appeared during build; staging retained")
    os.rename(staging, args.output)
    print(
        json.dumps(
            {
                "status": "complete",
                "manifest_sha256": sha256(args.output / "manifest.json"),
                "positive_keys": positive_known,
                "seconds": time.monotonic() - started,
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
        "--train-cache", type=Path, default=Path("/content/avito_ranker_cache_v2/train")
    )
    parser.add_argument("--exposure-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-rows", type=int, default=1_000_000)
    parser.add_argument("--budget-minutes", type=float, default=20)
    args = parser.parse_args()
    if not 1 <= args.block_rows <= 2_000_000 or not 0 < args.budget_minutes < float(
        "inf"
    ):
        parser.error("Use blocks <=2M rows and a positive finite time budget")
    build(args)
