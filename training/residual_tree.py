"""Fit a group-cross-fitted correction to the train-only transformer's logits."""

import argparse
import contextlib
import gc
import hashlib
import itertools
import json
import pickle
import shutil
import traceback
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from catboost import CatBoostRanker, Pool
from residual_features import FIELDS, ItemPrior, candidate_features, zscore
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

MEMBER = "nn_w5_e10_base_s951"


def write_json(path, obj):
    tmp = path.with_suffix(".partial.json")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def stage(project, work):
    raw = work / "competition"
    with zipfile.ZipFile(project / "archives/competition.zip") as archive:
        for entry in archive.infolist():
            rel = Path(entry.filename)
            if rel.is_absolute() or ".." in rel.parts or rel.parts[:1] != ("competition",):
                continue
            use = (
                "impressions" in rel.parts
                or ("item_embeddings" in rel.parts and rel.parts[1] in ("val", "test"))
                or rel.name == "sample_submission.parquet"
            )
            if not use or entry.is_dir():
                continue
            dest = work / rel
            if dest.exists() and dest.stat().st_size == entry.file_size:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(".partial")
            with archive.open(entry) as src, temp.open("wb") as target:
                shutil.copyfileobj(src, target, length=8 * 1024**2)
            temp.replace(dest)
    return raw


def feeds(raw, split, columns=None):
    files = sorted((raw / split / "impressions").glob("part-*.parquet"))
    if len(files) != 64:
        raise ValueError(f"Missing {split} shards")
    table = pq.read_table(files, columns=columns)
    return table.take(
        pc.sort_indices(table, sort_keys=[("timestamp", "ascending"), ("feed_id", "ascending")])
    )


def vectors(raw, split):
    folder = raw / split / "item_embeddings"
    meta = json.loads((folder / "data.meta").read_text())
    return np.memmap(
        folder / "data.memmap",
        dtype=meta["dtype"],
        mode="r",
        shape=tuple(meta["shape"]),
    )


def make_features(raw, split, saved, work, prior):
    table = feeds(raw, split)
    bank = vectors(raw, split)
    size = pc.list_value_length(table["item_id"]).to_numpy().astype(np.int64)
    ends = np.r_[0, np.cumsum(size)]
    meta = table.select(["feed_id", "user_id", "timestamp"]).to_pandas()
    meta["size"] = size
    vals = lambda key: pc.list_flatten(table[key]).to_numpy()
    items = vals("item_id")
    labels = vals("target") if split == "val" else None
    base = np.load(saved / f"{MEMBER}_trainonly_{split}.npy")
    suffix = "val_oof" if split == "val" else "test"
    adapted = np.load(saved / f"{MEMBER}_n2cpv3s3_{suffix}.npy")
    old_tree = np.load(saved / f"frozen_full80_{split}.npy")
    if not all(x.shape == items.shape and np.isfinite(x).all() for x in (base, adapted, old_tree)):
        raise ValueError(f"Score arrays differ from the {split} feed layout")
    path = work / f"{split}_features.npy"
    ready = path.with_suffix(".json")
    if ready.is_file():
        names = json.loads(ready.read_text())
        matrix = np.load(path, mmap_mode="r")
        if matrix.shape != (len(items), len(names)):
            raise ValueError("Incomplete saved feature matrix")
        return meta, items, labels, base, adapted, old_tree, names, matrix
    matrix, names = None, None
    for start in range(0, len(table), 64):
        for i, row in enumerate(table.slice(start, 64).to_pylist(), start):
            sl = slice(ends[i], ends[i + 1])
            features = candidate_features(row, bank, base[sl], old_tree[sl], prior)
            if matrix is None:
                names = sorted(features)
                matrix = np.lib.format.open_memmap(path, "w+", np.float32, (len(items), len(names)))
            for j, name in enumerate(names):
                matrix[sl, j] = features[name]
    matrix.flush()
    write_json(ready, names)
    print(
        f"{split}: {len(table)} feeds, {len(items)} candidates, {len(names)} features",
        flush=True,
    )
    return meta, items, labels, base, adapted, old_tree, names, matrix


def standardize(values, ends):
    result = np.empty(len(values), np.float32)
    for a, b in itertools.pairwise(ends):
        result[a:b] = zscore(values[a:b])
    return result


def per_feed(scores, y, ends):
    sizes = np.diff(ends)
    owners = np.repeat(np.arange(len(sizes)), sizes)
    order = np.lexsort((y, -scores, owners))
    position = np.arange(len(y)) - ends[owners]
    discount = 1 / np.log2(np.arange(sizes.max()) + 2)
    dcg = np.add.reduceat(y[order] * discount[position], ends[:-1])
    n = np.add.reduceat(y.astype(np.int32), ends[:-1])
    ideal = np.r_[0, np.cumsum(discount)][n]
    return np.divide(dcg, ideal, out=np.ones(len(n)), where=ideal > 0)


def groups(meta):
    user = meta.user_id.to_numpy(dtype=np.int64)
    return np.where(user != 0, user, -1 - np.arange(len(user)))


def fold_pool(features, labels, base, ends, feed_ids, names):
    mask = np.zeros(len(ends) - 1, dtype=bool)
    mask[feed_ids] = True
    row_mask = np.repeat(mask, np.diff(ends))
    y = labels[row_mask].astype("float32")
    sizes = np.diff(ends)[mask]
    group = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    stops = np.r_[0, sizes.cumsum()]
    n_pos = np.add.reduceat(y, stops[:-1])
    # QuerySoftMax weights each query by its target mass. Give clicked feeds equal weight.
    weights = np.repeat(1 / np.maximum(n_pos, 1), sizes)
    return Pool(
        features[row_mask],
        label=y,
        group_id=group,
        baseline=base[row_mask],
        weight=weights,
        feature_names=names,
        thread_count=3,
    )


def fit_model(features, labels, base, ends, feed_ids, names, path, task, signature):
    identity = {
        "run": signature,
        "train": hashlib.sha256(feed_ids.astype("<i8").tobytes()).hexdigest(),
        "names": names,
        "task": task,
    }
    receipt = path.with_suffix(".fit.json")
    if path.exists() and receipt.exists() and json.loads(receipt.read_text()) == identity:
        return CatBoostRanker().load_model(str(path))
    model = CatBoostRanker(
        iterations=450,
        depth=5,
        learning_rate=0.035,
        l2_leaf_reg=8,
        loss_function="QuerySoftMax",
        random_seed=951,
        border_count=64,
        task_type=task,
        thread_count=3,
        allow_writing_files=False,
        verbose=150,
    )
    pool = fold_pool(features, labels, base, ends, feed_ids, names)
    model.fit(pool)
    temp = path.with_suffix(".partial")
    model.save_model(str(temp))
    temp.replace(path)
    write_json(receipt, identity)
    return model


def paired(delta, meta):
    _, u = np.unique(groups(meta), return_inverse=True)
    sums, counts = np.bincount(u, weights=delta), np.bincount(u)
    rng = np.random.default_rng(951)
    samples = np.empty(2000)
    for i in range(len(samples)):
        idx = rng.integers(len(sums), size=len(sums))
        samples[i] = sums[idx].sum() / counts[idx].sum()
    return np.quantile(samples, [0.025, 0.975]).tolist()


def feature_audit(features, names, y, items, meta):
    """Observable signatures of the masked fields on repeated known items."""
    frame = pd.DataFrame(
        {
            k: features[:, names.index(k)]
            for k in (
                *FIELDS,
                "hours_from_first",
                "log_exposure",
                "smoothed_ctr",
                "train_seen",
            )
        }
    )
    frame["item_id"] = items
    frame["timestamp"] = np.repeat(meta.timestamp.to_numpy(), meta["size"])
    out = {}
    for name in FIELDS:
        known = frame.loc[frame.item_id > 0, ["item_id", "timestamp", name]]
        grouped = known.groupby("item_id")[name].agg(["size", "min", "max"])
        repeated = grouped[grouped["size"] > 1]
        order = known.sort_values(["item_id", "timestamp"], kind="stable")
        distinct_time = order.item_id.eq(order.item_id.shift()) & order.timestamp.gt(
            order.timestamp.shift()
        )
        increments = order[name].diff()[distinct_time].to_numpy()
        varying = increments[np.abs(increments) > 1e-6]
        change = features[:, names.index(name + "_minus_train_item_mean")]
        seen = frame.train_seen.to_numpy() > 0
        out[name] = {
            "observed_values": int(frame[name].nunique()),
            "repeated_known_items": len(repeated),
            "same_value_across_repeats": float((repeated["min"] == repeated["max"]).mean()),
            "successive_distinct_time_pairs": len(increments),
            "changed_pairs": len(varying),
            "fraction_increasing_among_changes": float(np.mean(varying > 0))
            if len(varying)
            else None,
            "mean_abs_within_category_deviation": float(
                np.abs(features[:, names.index(name + "_cat_center")]).mean()
            ),
            "fraction_ge_past_item_mean": float((change[seen] >= -1e-6).mean()),
            "within_feed_ranks_vs_click_spearman": float(
                spearmanr(features[:, names.index(name + "_pct")], y).statistic
            ),
            "vs_smoothed_past_ctr_on_seen_spearman": float(
                spearmanr(frame[name][seen], frame.smoothed_ctr[seen]).statistic
            ),
        }
    return out


def combine(base, corrected, adapted, ends):
    # The existing neural blend standardizes twice, before and after pooling its single member.
    def branch(x):
        return standardize(standardize(x, ends), ends)

    fixed = branch(adapted)
    return 0.5 * (branch(base) + fixed), 0.5 * (branch(corrected) + fixed)


def export(raw, file, meta, items, score):
    group = np.repeat(meta.feed_id.to_numpy(dtype=np.int32), meta["size"])
    data = pd.DataFrame({"feed_id": group, "item_id": items.astype(np.int32)})
    if data.duplicated().any() or not np.isfinite(score).all():
        raise ValueError("Duplicate submission key or invalid score")
    official = pq.read_table(
        raw / "sample_submission.parquet", columns=["feed_id", "item_id"]
    ).to_pandas()
    if (
        not pd.MultiIndex.from_frame(data)
        .sort_values()
        .equals(pd.MultiIndex.from_frame(official).sort_values())
    ):
        raise ValueError("Submission keys differ from the official sample")
    rng = np.random.default_rng(0)
    order = np.lexsort((rng.random(len(score)), score, group))
    sizes = data.groupby("feed_id", sort=True).size().to_numpy()
    position = np.arange(len(data)) - np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
    values = np.empty(len(score), np.float32)
    values[order] = position
    data["score"] = values
    tmp = file.with_suffix(".partial")
    data.to_parquet(tmp, index=False)
    tmp.replace(file)


def run(project, work, task):
    work.mkdir(parents=True, exist_ok=True)
    out = project / "runs/residual_catboost_v1"
    out.mkdir(parents=True, exist_ok=True)
    parent = project / "runs/baseline_opus_aeb69b77/compact"
    saved = parent / "runs/predictions"
    raw = stage(project, work)
    digest = hashlib.sha256()
    here = Path(__file__).resolve()
    for f in (
        here,
        here.with_name("residual_features.py"),
        *sorted(saved.glob(f"{MEMBER}_*.npy")),
        *sorted(saved.glob("frozen_full80_*.npy")),
    ):
        digest.update(f.name.encode())
        digest.update(f.read_bytes())
    with zipfile.ZipFile(project / "archives/competition.zip") as archive:
        for entry in archive.infolist():
            digest.update(f"{entry.filename} {entry.CRC}\n".encode())
    signature = digest.hexdigest()
    work = work / signature[:16]
    work.mkdir(exist_ok=True)
    ids = []
    earliest = np.inf
    for split in ("val", "test"):
        small = feeds(raw, split, ["timestamp", "feed_id", "item_id"])
        earliest = min(earliest, small["timestamp"].to_numpy().min())
        ids.append(pc.list_flatten(small["item_id"]).to_numpy())
    prior = ItemPrior(np.concatenate(ids))
    shards = sorted((raw / "train/impressions").glob("part-*.parquet"))
    if len(shards) != 512:
        raise ValueError("Incomplete train archive")
    prior_file = work / "item_prior.pkl"
    if prior_file.exists():
        with prior_file.open("rb") as handle:
            prior = pickle.load(handle)
    else:
        prior.scan(shards, earliest)
        tmp = prior_file.with_suffix(".partial")
        with tmp.open("wb") as handle:
            pickle.dump(prior, handle, protocol=5)
        tmp.replace(prior_file)
    meta, items, y, base, ft, old, names, x = make_features(raw, "val", saved, work, prior)
    ends = np.r_[0, meta["size"].cumsum()]
    refs = json.loads((parent / "submissions/single.json").read_text())
    ref, _ = combine(base, base, ft, ends)
    base_metric = per_feed(ref, y, ends)
    if (
        abs(base_metric.mean() - refs["combined_oof"]) > 2e-6
        or abs(per_feed(old, y, ends).mean() - 0.3658792059870133) > 1e-8
    ):
        raise ValueError("Validation score alignment failed for independent frozen models")
    write_json(out / "field_audit.json", feature_audit(x, names, y, items, meta))
    write_json(out / "features.json", names)
    folds = GroupKFold(5).split(meta, groups=groups(meta))
    correction = np.full(len(y), np.nan, np.float32)
    fold_receipts = []
    control_names = [
        "nn",
        "old_tree",
        "tree_minus_base_z",
        "nn_pct",
        "feed_size",
        "base_std",
        "leader_margin",
        "feed_top_margin",
    ]
    control_x = np.ascontiguousarray(x[:, [names.index(name) for name in control_names]])
    control_correction = np.full(len(y), np.nan, np.float32)
    for i, (tr, va) in enumerate(folds):
        fold_receipts.append(
            {
                "fold": i,
                "training_indices_sha256": hashlib.sha256(tr.astype("<i8").tobytes()).hexdigest(),
                "held_out_feeds": len(va),
            }
        )
        print(f"Training residual fold {i + 1}/5", flush=True)
        model = fit_model(x, y, base, ends, tr, names, out / f"fold{i}.cbm", task, signature)
        selected = np.zeros(len(meta), bool)
        selected[va] = True
        mask = np.repeat(selected, np.diff(ends))
        correction[mask] = model.predict(x[mask], thread_count=3)
        control = fit_model(
            control_x,
            y,
            base,
            ends,
            tr,
            control_names,
            out / f"score_control_fold{i}.cbm",
            task,
            signature,
        )
        control_correction[mask] = control.predict(control_x[mask], thread_count=3)
    if not np.isfinite(correction).all():
        raise ValueError("Incomplete OOF scores")
    ref, prediction = combine(base, base + correction, ft, ends)
    candidate = per_feed(prediction, y, ends)
    _, control_prediction = combine(base, base + control_correction, ft, ends)
    control_metric = per_feed(control_prediction, y, ends)
    delta = candidate - base_metric
    fold_parent = parent / "runs/checkpoints/w5_e10_base_s951_n2cpv3s3"
    if fold_parent.is_dir():
        import torch

        for receipt in fold_receipts:
            ck = torch.load(
                fold_parent / f"seed_{receipt['fold'] * 1000}.pt",
                map_location="cpu",
                weights_only=True,
            )
            receipt["identical_to_neural_fold"] = (
                ck["info"]["training_indices_sha256"] == receipt["training_indices_sha256"]
            )
        del ck
    cold = x[:, names.index("train_seen")] == 0
    cold_fraction = np.add.reduceat(cold.astype(int), ends[:-1]) / np.diff(ends)
    slices = {
        "more_than_half_cold": cold_fraction >= 0.5,
        "at_most_half_cold": cold_fraction < 0.5,
        "lists_ge_100": np.diff(ends) >= 100,
        "lists_lt_100": np.diff(ends) < 100,
    }
    segments = {
        k: {"feeds": int(mask.sum()), "delta": float(delta[mask].mean())}
        for k, mask in slices.items()
        if mask.any()
    }
    ci = paired(delta, meta)
    day = (meta.timestamp.to_numpy().astype(np.int64) + 10800) // 86400
    daily = {
        str(k): {"feeds": int((day == k).sum()), "delta": float(delta[day == k].mean())}
        for k in np.unique(day)
    }
    valid_gain = ci[0] > 0 and all(r["delta"] > 0 for r in daily.values() if r["feeds"] >= 100)
    summary = {
        "baseline": float(base_metric.mean()),
        "residual_oof": float(candidate.mean()),
        "delta": float(delta.mean()),
        "ci95": ci,
        "days": daily,
        "features": len(names),
        "val_feeds": len(meta),
        "recommend": bool(valid_gain),
        "full_refit": False,
    }
    summary["score_only_control_oof"] = float(control_metric.mean())
    summary["gain_over_score_only"] = float((candidate - control_metric).mean())
    summary["gain_over_score_only_ci95"] = paired(candidate - control_metric, meta)
    write_json(out / "oof.json", summary)
    write_json(out / "segments.json", {"folds": fold_receipts, "segments": segments})
    sizes = np.diff(ends)
    audit = pd.DataFrame(
        {
            "feed_id": np.repeat(meta.feed_id.to_numpy(), sizes),
            "item_id": items,
            "target": y,
            "user_id": np.repeat(meta.user_id.to_numpy(), sizes),
            "timestamp": np.repeat(meta.timestamp.to_numpy(), sizes),
            "train_unseen": cold,
            "base_score": base,
            "single_score": ref,
            "residual_score": prediction,
        }
    )
    audit_path = out / "avito_validation_scores.parquet"
    audit.to_parquet(audit_path.with_suffix(".partial"), index=False)
    audit_path.with_suffix(".partial").replace(audit_path)
    del audit
    np.savez_compressed(
        out / "validation_predictions.npz",
        feed_id=meta.feed_id,
        offsets=ends,
        item_id=items,
        correction=correction,
        score=prediction,
        ndcg=candidate,
        delta=delta,
    )
    print("OOF", json.dumps(summary), flush=True)
    # Save a full-data tree and its distinct submission even for an inconclusive experiment.
    model = fit_model(
        x, y, base, ends, np.arange(len(meta)), names, out / "full.cbm", task, signature
    )
    effect = model.get_feature_importance(type="PredictionValuesChange")
    summary["top_features"] = sorted(zip(names, map(float, effect)), key=lambda z: -z[1])[:15]
    del x, y, ft, old
    gc.collect()
    test, tid, _, tb, tf, _, tn, tx = make_features(raw, "test", saved, work, prior)
    if tn != names:
        raise ValueError("Train and test features differ")
    te = np.r_[0, test["size"].cumsum()]
    improvement = np.empty(len(tb), np.float32)
    for i in range(0, len(tb), 65536):
        improvement[i : i + 65536] = model.predict(tx[i : i + 65536], thread_count=3)
    original, final = combine(tb, tb + improvement, tf, te)
    # Validate aligned test logits against the existing, previously verified rank file.
    anchor = pq.read_table(parent / "submissions/single.parquet").to_pandas()
    query = pd.MultiIndex.from_arrays(
        [np.repeat(test.feed_id, test["size"]), tid], names=["feed_id", "item_id"]
    )
    rank = anchor.set_index(["feed_id", "item_id"]).score.reindex(query).to_numpy()
    if not np.isfinite(rank).all():
        raise ValueError("Archived test candidate keys differ")
    bad = 0
    for a, b in itertools.pairwise(te):
        ordered = original[a:b][np.argsort(rank[a:b])]
        bad += np.count_nonzero(np.diff(ordered) < -1e-5)
    if bad:
        raise ValueError(f"Archived neural and reconstructed test ordering disagree in {bad} pairs")
    output = out / "residual_catboost.parquet"
    export(raw, output, test, tid, final)
    summary.update(
        full_refit=True,
        test_rows=len(tid),
        test_feeds=len(test),
        file=output.name,
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
    )
    write_json(out / "result.json", summary)
    print("RESULT", json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project", type=Path, default=Path("/content/drive/MyDrive/avito_ml_2026")
    )
    parser.add_argument("--work", type=Path, default=Path("/content/avito_residual"))
    parser.add_argument("--task", choices=["CPU", "GPU", "auto"], default="auto")
    args = parser.parse_args()
    if args.task == "auto":
        from catboost.utils import get_gpu_device_count

        args.task = "GPU" if get_gpu_device_count() else "CPU"
    logs = args.project / "runs/residual_catboost_v1"
    logs.mkdir(exist_ok=True, parents=True)
    with (
        (logs / "training.log").open("a", encoding="utf-8", buffering=1) as stream,
        contextlib.redirect_stdout(stream),
        threadpool_limits(limits=1),
    ):
        print(f"CatBoost device: {args.task}", flush=True)
        try:
            run(args.project, args.work, args.task)
        except Exception:
            traceback.print_exc(file=stream)
            raise
