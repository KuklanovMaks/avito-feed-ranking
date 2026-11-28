"""Immutable past-label statistics; CPU only, with one explicit temporal contract."""

import hashlib
import importlib.util
import json
import os
import time
from datetime import datetime, timedelta
from datetime import time as calendar_time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ALPHA = 100.0
TIMEZONE = "Europe/Moscow"
SCHEMA = "avito-past-positive-index-v1"
SOURCE_SHA256 = "b2a6bde7f96f6a7286371f525090e98604b4e512c6c32f696a3ef2da62b45535"


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def source_digest(source):
    result = hashlib.sha256()
    for path in sorted((Path(source) / "avito_ranker").glob("*.py")):
        result.update(path.name.encode())
        result.update(path.read_bytes())
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def check_deadline(deadline):
    if time.monotonic() > deadline:
        raise TimeoutError("CPU work exceeded its wall-time budget")


def calendar_boundaries(minimum, maximum):
    zone = ZoneInfo(TIMEZONE)
    first = datetime.fromtimestamp(int(minimum), zone).date()
    last = datetime.fromtimestamp(int(maximum), zone).date()
    dates = [first + timedelta(days=i) for i in range((last - first).days + 2)]
    boundaries = np.array(
        [
            int(datetime.combine(day, calendar_time(), zone).timestamp())
            for day in dates
        ],
        dtype=np.int64,
    )
    return boundaries, np.array([str(day) for day in dates[:-1]])


def day_cutoffs(timestamps):
    timestamps = np.asarray(timestamps, dtype=np.int64)
    if timestamps.ndim != 1 or not len(timestamps):
        raise ValueError("Expected a nonempty vector of feed timestamps")
    boundaries, _ = calendar_boundaries(timestamps.min(), timestamps.max())
    return boundaries[np.searchsorted(boundaries, timestamps, side="right") - 1]


def cache_arrays(directory, expected_split):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema"] != "avito-feed-v1" or manifest["split"] != expected_split:
        raise ValueError(
            f"Expected labeled {expected_split} cache with avito-feed-v1 schema"
        )
    feeds, candidates = int(manifest["feeds"]), int(manifest["candidates"])
    layout = {
        "candidate_offsets": ("int64", feeds + 1),
        "item_id": ("int32", candidates),
        "target": ("int8", candidates),
        "timestamp": ("int32", feeds),
        "positives": ("int32", feeds),
        "feed_id": ("int32", feeds),
        "user_id": ("int32", feeds),
    }
    arrays = {}
    for name, (dtype, count) in layout.items():
        filename = directory / f"{name}.bin"
        if filename.stat().st_size != count * np.dtype(dtype).itemsize:
            raise ValueError(f"Wrong cache file size: {filename}")
        arrays[name] = np.memmap(filename, mode="r", dtype=dtype, shape=(count,))
    offsets = arrays["candidate_offsets"]
    if offsets[0] != 0 or offsets[-1] != candidates or np.any(np.diff(offsets) <= 0):
        raise ValueError("Candidate offsets do not cover complete nonempty feeds")
    if np.any(arrays["timestamp"] < 0) or int(arrays["timestamp"].max()) >= 2**32 - 1:
        raise ValueError("Timestamps exceed the composite-key contract")
    return arrays, manifest


def input_identity(directory):
    directory = Path(directory)
    result = {}
    for name in (
        "manifest.json",
        "item_id.bin",
        "target.bin",
        "timestamp.bin",
        "candidate_offsets.bin",
        "positives.bin",
    ):
        path = directory / name
        result[name] = {
            "bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
            "sha256": sha256(path),
        }
    return result


def load_exposure(source, directory, train_cache):
    if source_digest(source) != SOURCE_SHA256:
        raise ValueError("Expected the frozen unified-signals source")
    path = Path(source) / "avito_ranker/exposure.py"
    spec = importlib.util.spec_from_file_location("frozen_targetfree_exposure", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ExposureIndex(directory, [train_cache], "cpu")


def prior_counts(keys, item_ids, cutoffs):
    ids = np.asarray(item_ids, dtype=np.int64)
    cutoffs = np.asarray(cutoffs, dtype=np.int64)
    if (
        ids.ndim != 1
        or ids.shape != cutoffs.shape
        or np.any(ids < 0)
        or np.any(ids >= 2**31)
    ):
        raise ValueError("Expected aligned flat known-item IDs and cutoffs")
    if np.any(cutoffs < 0) or np.any(cutoffs >= 2**32):
        raise ValueError("Cutoff outside the composite-key contract")
    prefix = ids << 32
    first = np.searchsorted(keys, prefix, side="left")
    stop = np.searchsorted(keys, prefix + cutoffs, side="left")
    return np.where(ids > 0, stop - first, 0).astype(np.int64)


def posterior_features(counts, positives, global_count, global_positive):
    counts, positives = np.asarray(counts), np.asarray(positives)
    global_count, global_positive = (
        np.asarray(global_count),
        np.asarray(global_positive),
    )
    if (
        np.any(positives < 0)
        or np.any(positives > counts)
        or np.any(global_positive < 0)
        or np.any(global_positive > global_count)
    ):
        raise ValueError("Positive counts exceed their exposure denominator")
    available = global_count > 0
    if np.any((~available) & ((counts > 0) | (positives > 0))):
        raise ValueError(
            "An item cannot have observations before the global prior exists"
        )
    mu = np.divide(
        global_positive,
        global_count,
        out=np.zeros_like(global_count, dtype=np.float64),
        where=available,
    )
    posterior = (positives + ALPHA * mu) / (counts + ALPHA)

    # Clipping is numerical only; unavailable priors remain marked unavailable and contribute zero.
    def logit(value):
        clipped = np.clip(value, 1e-12, 1 - 1e-12)
        return np.log(clipped) - np.log1p(-clipped)

    lift = np.where(available & (counts > 0), logit(posterior) - logit(mu), 0)
    features = np.column_stack([np.log1p(positives), lift]).astype(np.float32)
    if not np.isfinite(features).all():
        raise FloatingPointError("Past-target features must be finite")
    return features, mu, available


class PositiveIndex:
    def __init__(self, directory, exposure, train_cache):
        directory, train_cache = Path(directory), Path(train_cache)
        self.manifest_sha256 = sha256(directory / "manifest.json")
        self.manifest = json.loads((directory / "manifest.json").read_text())
        m = self.manifest
        if (
            m["schema"] != SCHEMA
            or m["alpha"] != ALPHA
            or m["timezone"] != TIMEZONE
            or m["source_sha256"] != SOURCE_SHA256
            or m["helpers"]["contract.py"] != sha256(Path(__file__))
        ):
            raise ValueError("Past-target index contract differs")
        if m["exposure_manifest_sha256"] != exposure.manifest_sha256:
            raise ValueError(
                "Exposure index differs from the positive index denominator"
            )
        if m["source_cache_identity"] != input_identity(train_cache):
            raise ValueError(
                "Training labels or source files differ from the positive index"
            )
        self.exposure = exposure
        for name, identity in m["files"].items():
            path = (directory / name).resolve()
            if (
                path.parent != directory.resolve()
                or path.stat().st_size != identity["bytes"]
                or sha256(path) != identity["sha256"]
            ):
                raise ValueError(f"Index file identity differs: {name}")
        self.keys = (
            np.memmap(
                directory / "positive_keys.bin",
                mode="r",
                dtype="int64",
                shape=(m["positive_known_occurrences"],),
            )
            if m["positive_known_occurrences"]
            else np.empty(0, dtype=np.int64)
        )
        previous = 0
        for start in range(0, len(self.keys), 1_000_000):
            chunk = self.keys[start : start + 1_000_000]
            if (
                chunk[0] < previous
                or np.any(chunk[1:] < chunk[:-1])
                or np.any((chunk >> 32) <= 0)
            ):
                raise ValueError("Positive keys are not sorted known-item events")
            previous = int(chunk[-1])
        with np.load(directory / "daily_global.npz", allow_pickle=False) as daily:
            self.starts, self.daily_n, self.daily_p = (
                daily["day_starts"],
                daily["count"],
                daily["positive"],
            )
        expected_boundaries, _ = calendar_boundaries(
            m["timestamp_min"], m["timestamp_max"]
        )
        if (
            not np.array_equal(self.starts, expected_boundaries[:-1])
            or self.daily_n.shape != self.starts.shape
            or self.daily_p.shape != self.starts.shape
            or np.any(self.daily_p < 0)
            or np.any(self.daily_p > self.daily_n)
        ):
            raise ValueError(
                "Daily prior arrays violate the Moscow calendar/count contract"
            )
        self.prefix_n = np.r_[0, np.cumsum(self.daily_n)]
        self.prefix_p = np.r_[0, np.cumsum(self.daily_p)]
        if (
            self.prefix_n[-1] != m["candidate_occurrences"]
            or self.prefix_p[-1] != m["positive_all_occurrences"]
        ):
            raise ValueError("Daily global totals do not match the source count")

    def query(self, ids, timestamps, owners, mode):
        ids = np.asarray(ids, dtype=np.int64)
        timestamps = np.asarray(timestamps, dtype=np.int64)
        owners = np.asarray(owners, dtype=np.int64)
        if (
            timestamps.ndim != 1
            or not len(timestamps)
            or ids.ndim != 1
            or owners.shape != ids.shape
            or np.any(owners < 0)
            or np.any(owners >= len(timestamps))
        ):
            raise ValueError("Expected flat item IDs and aligned in-batch feed owners")
        if mode == "train":
            if (
                timestamps.min() < self.manifest["timestamp_min"]
                or timestamps.max() > self.manifest["timestamp_max"]
            ):
                raise ValueError(
                    "Train query timestamps are outside the training source"
                )
            cutoffs = day_cutoffs(timestamps)
        elif mode == "val":
            if timestamps.min() <= self.manifest["timestamp_max"]:
                raise ValueError(
                    "Frozen train-only validation requires strictly later validation timestamps"
                )
            cutoffs = np.full(
                len(timestamps), self.manifest["timestamp_max"] + 1, dtype=np.int64
            )
        else:
            raise ValueError(
                "Choose train previous-completed-day or val frozen-train mode"
            )
        prior_days = np.searchsorted(self.starts, cutoffs, side="left")
        gn, gp = self.prefix_n[prior_days], self.prefix_p[prior_days]
        n = prior_counts(self.exposure.keys, ids, cutoffs[owners])
        p = prior_counts(self.keys, ids, cutoffs[owners])
        features, _, _ = posterior_features(n, p, gn[owners], gp[owners])
        mu = np.divide(gp, gn, out=np.zeros_like(gn, dtype=np.float64), where=gn > 0)
        return {
            "features": features,
            "prior_count": n,
            "prior_positive": p,
            "feed_cutoff": cutoffs,
            "feed_global_mu": mu,
            "feed_prior_available": gn > 0,
        }
