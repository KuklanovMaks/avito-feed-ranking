"""Evaluate one fixed 10% blend with the saved 80-feature tree on CPU.

Run score and compare in separate processes with their respective avito_ranker
packages on PYTHONPATH. The official validation labels enter only compare.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


class PastExposure:
    """Exact train count and earliest showing for eval items after train ends."""

    def __init__(self, flat):
        train = flat / "train"
        items = np.load(train / "cand_item_id.npy", mmap_mode="r")
        owners = np.load(train / "cand_fidx.npy", mmap_mode="r")
        times = pd.read_parquet(train / "feeds.parquet", columns=["timestamp"]).timestamp.to_numpy()
        self.last_time = times.max()
        self.manifest_sha256 = "strict-past-competition-train-candidates"
        wanted = [np.load(flat / s / "cand_item_id.npy") for s in ("val", "test")]
        keys = np.unique(np.concatenate(wanted))
        self.index = pd.Index(keys[keys > 0])
        self.count = np.zeros(len(self.index), dtype=np.int32)
        self.first = np.full(len(self.index), np.iinfo(np.int64).max, dtype=np.int64)
        for start in range(0, len(items), 1_000_000):
            block = slice(start, start + 1_000_000)
            positions = self.index.get_indexer(items[block])
            seen = positions >= 0
            np.add.at(self.count, positions[seen], 1)
            np.minimum.at(self.first, positions[seen], times[owners[block][seen]])

    def query(self, items, times, mask):
        items, times, mask = map(np.asarray, (items, times, mask))
        if (times <= self.last_time).any():
            raise ValueError("Evaluation includes a feed before the end of training")
        k = self.index.get_indexer(items.ravel()).reshape(items.shape)
        valid = mask & (k >= 0) & (self.count[k] > 0)
        idx = k[valid]
        hours = (np.broadcast_to(times[:, None], k.shape)[valid] - self.first[idx]) / 3600
        result = np.zeros((*items.shape, 3), dtype=np.float32)
        result[valid] = np.column_stack(
            (
                np.log1p(self.count[idx].astype(float)),
                np.log1p(hours),
                np.ones(len(idx)),
            )
        )
        return result


def score(args):
    import torch
    from catboost import CatBoostRanker, Pool
    from features import feature_names, scalar_matrix

    from avito_ranker.data import FeedDataset, collate_feeds
    from avito_ranker.features import EmbeddingStore, prepare_batch
    from avito_ranker.preprocessing import prepare_split

    torch.set_num_threads(args.threads)
    report = json.loads((args.tree / "report.json").read_text())
    weights = args.tree / "model.cbm"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != report["model_sha256"]:
        raise ValueError("Tree weights do not match the original training report")
    model = CatBoostRanker().load_model(str(weights))
    names = feature_names("full", True)
    if model.feature_names_ != names:
        raise ValueError("Frozen tree feature order changed")
    exposure = PastExposure(args.flat)
    for split in args.splits:
        data = args.data / split
        cache = args.temp / "legacy" / split
        prepare_split(data, cache)
        dataset = FeedDataset([cache])
        store = EmbeddingStore([data], device="cpu", exposure_index=exposure)
        store.validate_dataset(dataset)
        feeds = pd.read_parquet(args.flat / split / "feeds.parquet").set_index(
            "feed_id", verify_integrity=True
        )
        flat_items = np.load(args.flat / split / "cand_item_id.npy", mmap_mode="r")
        scores = np.full(len(flat_items), np.nan, dtype=np.float64)
        with torch.inference_mode():
            for start in range(0, len(dataset), 64):
                rows = [dataset[i] for i in range(start, min(start + 64, len(dataset)))]
                batch = prepare_batch(collate_feeds(rows), store)
                frame = pd.DataFrame(scalar_matrix(batch, "full", True), columns=names)
                frame["candidate_category"] = frame["candidate_category"].astype(np.int32)
                pred = model.predict(
                    Pool(frame, cat_features=["candidate_category"]),
                    thread_count=args.threads,
                )
                offset = 0
                for row in rows:
                    base, count = feeds.loc[int(row["feed_id"]), ["cand_off", "M"]].to_numpy(
                        dtype=np.int64
                    )
                    positions = slice(base, base + count)
                    np.testing.assert_array_equal(flat_items[positions], row["item_id"])
                    scores[positions] = pred[offset : offset + count]
                    offset += count
        if not np.isfinite(scores).all():
            raise ValueError("Missing candidate predictions")
        np.save(args.temp / f"tree_{split}.npy", scores)
        print(f"Verified {split}: {len(dataset)} feeds, {len(scores)} scores", flush=True)


def compare(args):
    from avito_ranker.data.flatten import moscow_day, read_flat
    from avito_ranker.ensemble.build import final_score, pool_members
    from avito_ranker.ensemble.config import load_ensemble_config
    from avito_ranker.ensemble.feeds import load_feed_index
    from avito_ranker.ensemble.submission import write_submission
    from avito_ranker.ensemble.zscore import feed_zscore
    from avito_ranker.metrics import ndcg_per_feed

    config = load_ensemble_config(args.checkout / "configs/ensembles/fd16p20_m04_02.toml")
    folder = args.results / "submissions"
    ref = json.loads((folder / "single.json").read_text())

    def predictions(split):
        feeds = load_feed_index(split)
        branches = pool_members(
            config,
            ("w5_e10_base_s951",),
            split,
            feeds,
            args.results / "runs/predictions",
        )
        neural = final_score(branches, feeds, config.finetuned_weight).astype("float32")
        tree = np.load(args.temp / f"tree_{split}.npy")
        blend = (0.90 * feed_zscore(feeds, neural) + 0.10 * feed_zscore(feeds, tree)).astype(
            "float32"
        )
        return feeds, neural, tree, blend

    feeds, neural, tree, blend = predictions("val")
    y = read_flat("val", "cand_target")
    base, standalone, mixed = [
        ndcg_per_feed(s, y, feeds.offsets, feeds.sizes) for s in (neural, tree, blend)
    ]
    np.testing.assert_allclose(base.mean(), ref["combined_oof"], rtol=0, atol=1e-9)
    with np.load(args.tree / "validation_per_feed.npz") as saved:
        archived = pd.Series(saved["ndcg_original"], index=saved["feed_id"])
        np.testing.assert_allclose(
            standalone,
            archived.loc[feeds.table["feed_id"].to_numpy()],
            rtol=0,
            atol=1e-6,
        )
    delta = mixed - base
    days = moscow_day(feeds.table["timestamp"].to_numpy())
    by_day = {str(d): float(delta[days == d].mean()) for d in np.unique(days)}
    _, user = np.unique(feeds.table["user_id"].to_numpy(), return_inverse=True)
    sums, counts = np.bincount(user, weights=delta), np.bincount(user)
    rng = np.random.default_rng(951)
    resampled = []
    for _ in range(1000):
        k = rng.integers(len(counts), size=len(counts))
        resampled.append(sums[k].sum() / counts[k].sum())
    lo, hi = np.quantile(resampled, [0.025, 0.975])
    accept = bool(lo > 0 and min(by_day.values()) > 0)
    result = dict(
        neural=base.mean(),
        tree=standalone.mean(),
        blend=mixed.mean(),
        delta=delta.mean(),
        user_bootstrap_ci95=[lo, hi],
        delta_by_moscow_day=by_day,
        accept=accept,
    )
    if accept:
        output = folder / "single_tree10.parquet"
        temp = output.with_suffix(".partial")
        write_submission(predictions("test")[-1], temp)
        temp.replace(output)
    temp = folder / "frozen_tree_check.partial.json"
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(folder / "frozen_tree_check.json")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    root = Path("/content/avito_ml_2026")
    drive = Path("/content/drive/MyDrive/avito_ml_2026")
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["score", "compare"])
    parser.add_argument("--data", type=Path, default=root / "competition")
    parser.add_argument("--flat", type=Path, default=root / "opus_cache_aeb69b77/data/flat")
    parser.add_argument("--tree", type=Path, default=drive / "runs/catboost_full_v1/feeds_100000")
    parser.add_argument(
        "--results", type=Path, default=drive / "runs/baseline_opus_aeb69b77/compact"
    )
    parser.add_argument("--temp", type=Path, default=root / "frozen_tree")
    parser.add_argument("--checkout", type=Path, default=Path("/content/avito-public-aeb69b77"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val", "test"])
    args = parser.parse_args()
    args.temp.mkdir(parents=True, exist_ok=True)
    if args.phase == "score":
        score(args)
    else:
        compare(args)
