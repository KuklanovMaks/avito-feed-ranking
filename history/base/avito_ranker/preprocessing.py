"""Ordered Parquet staging with optional bounded parallel CPU conversion."""

import hashlib
import json
import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm.auto import tqdm

from .schema import ARRAY_LAYOUT, SCHEMA_VERSION


def _parquet_signature(path):
    # Footer metadata is stable after copying/unpacking, unlike filesystem mtime.
    with path.open("rb") as source:
        source.seek(-8, 2)
        length = int.from_bytes(source.read(4), "little")
        source.seek(-8 - length, 2)
        digest = hashlib.sha256(source.read(length)).hexdigest()
    return {"name": path.name, "bytes": path.stat().st_size, "footer_sha256": digest}


def _bank_signature(path):
    # Identity guard, not a cryptographic checksum of the entire large bank.
    size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for offset in (0, max(0, size // 2 - 65536), max(0, size - 131072)):
            source.seek(offset)
            digest.update(source.read(131072))
    return {"bytes": size, "sample_sha256": digest.hexdigest()}


def source_manifest(split_dir: Path) -> dict:
    paths = sorted((split_dir / "impressions").glob("part-*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No impression shards in {split_dir}")
    meta = json.loads((split_dir / "item_embeddings/data.meta").read_text())
    sources = [_parquet_signature(p) for p in paths]
    bank = split_dir / "item_embeddings/data.memmap"
    return {
        "schema": SCHEMA_VERSION,
        "split": split_dir.name,
        "sources": sources,
        "embedding_meta": meta,
        "embedding_file": _bank_signature(bank),
    }


def fingerprint(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def _midrank(values: np.ndarray) -> np.ndarray:
    ordered = np.sort(values)
    left = np.searchsorted(ordered, values, side="left")
    right = np.searchsorted(ordered, values, side="right")
    return (left + right) / (2.0 * len(values))


def _feed_arrays(row: dict, embedding_rows: int, labeled: bool) -> dict:
    """Validate source integrity once, before narrowing integer storage types."""
    m, h = len(row["item_id"]), len(row["history__item_id"])
    if m == 0 or h > 256:
        raise ValueError(f"Invalid lengths in feed {row['feed_id']}: M={m}, H={h}")
    candidates = [
        "item_id",
        "category_id",
        "item_id__embedding_idx",
        *[f"f{i}" for i in range(1, 6)],
    ]
    histories = [
        "history__" + name
        for name in (
            "item_id",
            "category_id",
            "event_type",
            "event_source",
            "item_id__embedding_idx",
        )
    ]
    if labeled:
        candidates.append("target")
    for name in candidates + histories + ["user_embedding"]:
        expected = 128 if name == "user_embedding" else h if name.startswith("history__") else m
        if row[name] is None or len(row[name]) != expected or any(x is None for x in row[name]):
            raise ValueError(f"Unaligned/null {name}, feed {row['feed_id']}")
    if any(row[name] is None for name in ("feed_id", "user_id", "timestamp")):
        raise ValueError("Null scalar feed metadata.")
    for name in ("item_id", "history__item_id"):
        if (np.asarray(row[name]) < 0).any():
            raise ValueError(f"Negative identity: {name}, feed {row['feed_id']}")
    for name, maximum in (
        ("category_id", 53),
        ("history__category_id", 53),
        ("history__event_type", 10),
        ("history__event_source", 30),
    ):
        values = np.asarray(row[name])
        if ((values < 0) | (values > maximum)).any():
            raise ValueError(f"Unknown code range: {name}, feed {row['feed_id']}")
    for name in ("item_id__embedding_idx", "history__item_id__embedding_idx"):
        values = np.asarray(row[name])
        if ((values < -1) | (values >= embedding_rows)).any():
            raise ValueError(f"Embedding index out of bounds: {name}, feed {row['feed_id']}")
    features = np.asarray([row[f"f{i}"] for i in range(1, 6)], dtype=np.float32).T
    if not np.isfinite(features).all():
        raise ValueError(f"Nonfinite f feature, feed {row['feed_id']}")
    target = np.asarray(row["target"] if labeled else [-1] * m, dtype=np.int8)
    if labeled and not np.isin(target, [0, 1]).all():
        raise ValueError(f"Nonbinary target, feed {row['feed_id']}")

    category = np.asarray(row["category_id"], dtype=np.int64)
    history_category = np.asarray(row["history__category_id"], dtype=np.int64)
    history_ids = np.asarray(row["history__item_id"], dtype=np.int64)
    known_ids = history_ids > 0
    unique, inverse, counts = np.unique(
        history_ids[known_ids], return_inverse=True, return_counts=True
    )
    multiplicity = np.zeros(h, dtype=np.float32)
    multiplicity[known_ids] = np.log1p(counts[inverse])
    n_known = int(known_ids.sum())
    repeat = 1 - len(unique) / n_known if n_known else 0.0
    category_counts = np.bincount(category, minlength=54)
    history_counts = np.bincount(history_category, minlength=54)
    known_categories = int((history_category > 0).sum())
    first = np.full(54, h, dtype=np.int64)
    np.minimum.at(first, history_category, np.arange(h))
    seen = (category > 0) & (history_counts[category] > 0)
    candidate_share = np.where(category > 0, category_counts[category] / m, 0)
    history_share = np.where(category > 0, history_counts[category] / max(known_categories, 1), 0)
    last_position = np.where(seen, np.log1p(first[category]), 0)
    ranks = np.stack([_midrank(features[:, i]) for i in range(5)], axis=1)
    phase = 2 * np.pi * (row["timestamp"] % 86400) / 86400

    return {
        "feed_id": row["feed_id"],
        "user_id": row["user_id"],
        "timestamp": row["timestamp"],
        "user_vector": row["user_embedding"],
        "feed_static": [
            h,
            m,
            known_categories,
            n_known,
            repeat,
            row["user_id"] > 0,
            np.sin(phase),
            np.cos(phase),
        ],
        "positives": target.sum() if labeled else -1,
        "candidate_static": np.column_stack(
            [features, ranks, candidate_share, history_share, last_position]
        ),
        "candidate_flags": np.column_stack([seen, np.asarray(row["item_id"]) > 0]),
        "candidate_category": category,
        "candidate_index": row["item_id__embedding_idx"],
        "item_id": row["item_id"],
        "target": target,
        "history_category": history_category,
        "history_type": row["history__event_type"],
        "history_source": row["history__event_source"],
        "history_index": row["history__item_id__embedding_idx"],
        "history_aux": np.column_stack([known_ids, multiplicity]),
    }


def _encode_batch(batch, embedding_rows, labeled):
    """Convert one Arrow batch; offsets are cumulative within this batch only."""
    buffered = {name: [] for name in ARRAY_LAYOUT}
    candidates = histories = 0
    for row in batch.to_pylist():
        values = _feed_arrays(row, embedding_rows, labeled)
        candidates += len(row["item_id"])
        histories += len(row["history__item_id"])
        values.update(candidate_offsets=candidates, history_offsets=histories)
        for name, value in values.items():
            buffered[name].append(np.asarray(value, dtype=ARRAY_LAYOUT[name][0]).reshape(-1))
    return {
        name: np.concatenate(parts) if parts else np.empty(0, dtype=ARRAY_LAYOUT[name][0])
        for name, parts in buffered.items()
    }


def _encoded_batches(shards, columns, embedding_rows, labeled, workers):
    """Bound pending work and consume FIFO so on-disk row order never changes."""

    def batches():
        for path in shards:
            with pq.ParquetFile(path) as source:
                yield from source.iter_batches(batch_size=512, columns=columns)

    if workers <= 1:
        for batch in batches():
            yield _encode_batch(batch, embedding_rows, labeled)
        return

    pending = deque()
    limit = min(16, 2 * workers)
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        try:
            for batch in batches():
                pending.append(pool.submit(_encode_batch, batch, embedding_rows, labeled))
                if len(pending) == limit:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def prepare_split(split_dir: str | Path, cache_dir: str | Path, workers: int = 0) -> Path:
    """Build/reuse a cache; workers=8 enables ordered, bounded spawn conversion."""
    if not isinstance(workers, int) or workers < 0:
        raise ValueError("workers must be a nonnegative integer; 0/1 select serial conversion.")
    split_dir, cache_dir = Path(split_dir), Path(cache_dir)
    source = source_manifest(split_dir)
    signature = fingerprint(source)
    if (cache_dir / "manifest.json").exists():
        saved = json.loads((cache_dir / "manifest.json").read_text())
        if saved["fingerprint"] != signature:
            raise ValueError("Source/schema changed. Choose a new cache directory.")
        return cache_dir
    staging = cache_dir.with_name(cache_dir.name + ".building")
    if staging.exists():
        raise FileExistsError(
            f"Incomplete preparation in {staging}. "
            "Choose a new cache path; completed caches are reusable."
        )
    staging.mkdir(parents=True, exist_ok=False)
    labeled = split_dir.name != "test"
    columns = [
        "feed_id",
        "user_id",
        "timestamp",
        "user_embedding",
        "item_id",
        "category_id",
        "item_id__embedding_idx",
        *[f"f{i}" for i in range(1, 6)],
        *[
            "history__" + name
            for name in (
                "item_id",
                "category_id",
                "event_type",
                "event_source",
                "item_id__embedding_idx",
            )
        ],
    ]
    if labeled:
        columns.append("target")
    feeds = candidates = histories = 0
    with ExitStack() as stack:
        outputs = {
            name: stack.enter_context((staging / f"{name}.bin").open("wb")) for name in ARRAY_LAYOUT
        }
        np.asarray([0], dtype=np.int64).tofile(outputs["candidate_offsets"])
        np.asarray([0], dtype=np.int64).tofile(outputs["history_offsets"])
        shards = sorted((split_dir / "impressions").glob("part-*.parquet"))
        total_feeds = sum(pq.read_metadata(path).num_rows for path in shards)
        encoded = _encoded_batches(
            shards, columns, source["embedding_meta"]["shape"][0], labeled, workers
        )
        stack.callback(encoded.close)
        with tqdm(total=total_feeds, desc=f"Prepare {split_dir.name}", unit="feed") as progress:
            for arrays in encoded:
                count = len(arrays["feed_id"])
                if not count:
                    continue
                arrays["candidate_offsets"] += candidates
                arrays["history_offsets"] += histories
                candidates = int(arrays["candidate_offsets"][-1])
                histories = int(arrays["history_offsets"][-1])
                feeds += count
                for name, values in arrays.items():
                    values.tofile(outputs[name])
                progress.update(count)
        if feeds != total_feeds:
            raise ValueError(
                f"Converted {feeds} feeds, expected {total_feeds} from Parquet metadata."
            )
    manifest = {
        **source,
        "fingerprint": signature,
        "feeds": feeds,
        "candidates": candidates,
        "histories": histories,
        "labeled": labeled,
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    staging.rename(cache_dir)
    return cache_dir
