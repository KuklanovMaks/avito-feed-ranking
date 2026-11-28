"""Evaluate one conditional top-rank swap and describe shared misses on randomized slates."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import hypergeom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PROJECT = Path("/content/drive/MyDrive/avito_ml_2026")
WORK = Path("/content/avito_audit")
PARENT = PROJECT / "runs/baseline_opus_aeb69b77/compact/runs/predictions"
LEGACY = PROJECT / "reports/ce35_error_export_v3"
FEATURES = [
    "challenger_new_rank",
    "leader_old_rank",
    "challenger_old_rank",
    "old_margin",
    "train_only_margin",
    "recent_similarity_delta",
    "user_similarity_delta",
    "same_category",
    "history_length",
    "feed_length",
    "user_vector_missing",
]


def load_arrays():
    metadata = np.load(LEGACY / "val_per_feed.npz")
    order = np.lexsort((metadata["feed_id"], metadata["timestamp"]))
    meta = {k: metadata[k][order] for k in metadata.files}
    columns = [
        "feed_id",
        "candidate_position",
        "item_id",
        "target",
        "score",
        "category_id",
        "recent10_max_cosine",
        "user_item_cosine",
    ]
    table = pq.read_table(LEGACY / "val_scores.parquet", columns=columns)
    rows = {k: table[k].to_numpy() for k in columns}
    feed = meta["feed_id"]
    by_id = np.argsort(feed)
    group = by_id[np.searchsorted(feed[by_id], rows["feed_id"])]
    order = np.lexsort((rows["candidate_position"], group))
    rows = {k: v[order] for k, v in rows.items()}
    ends = np.r_[0, meta["candidate_count"].astype("int64").cumsum()]
    owners = np.repeat(np.arange(len(feed)), np.diff(ends))
    assert np.array_equal(rows["feed_id"], feed[owners])
    assert np.array_equal(rows["candidate_position"], np.arange(len(owners)) - ends[owners])
    prefix = "nn_w5_e10_base_s951_"
    base = np.load(PARENT / (prefix + "trainonly_val.npy"))
    ft = np.load(PARENT / (prefix + "n2cpv3s3_val_oof.npy"))
    return meta, rows, ends, owners, base, ft


def normalized(x, ends):
    z = np.empty_like(x)
    for a, b in zip(ends[:-1], ends[1:]):
        v = x[a:b]
        z[a:b] = (v - v.mean()) / (v.std() + 1e-9)
    return z


def cluster_interval(delta, users, feed):
    if not len(delta):
        return [None, None]
    group = np.where(users != 0, users.astype("int64"), -1 - feed.astype("int64"))
    _, ids = np.unique(group, return_inverse=True)
    sizes = np.bincount(ids)
    sums = np.bincount(ids, weights=delta)
    rng = np.random.default_rng(2511)
    estimates = []
    for _ in range(2000):
        picked = rng.integers(len(sizes), size=len(sizes))
        estimates.append(sums[picked].sum() / sizes[picked].sum())
    return list(np.quantile(estimates, [0.025, 0.975]))


def rank(score, items, owners, pos):
    order = np.lexsort((items, -score, owners))
    ranks = np.empty(len(score), np.int32)
    ranks[order] = pos + 1
    return order, ranks


def ndcg(score, labels, owners, ends, pos, discount, ideal):
    order = np.lexsort((labels, -score, owners))
    dcg = np.add.reduceat(labels[order] * discount[pos], ends[:-1])
    return np.divide(dcg, ideal, out=np.ones_like(dcg), where=ideal > 0)


def bin_summary(p, valid, direction):
    counts = {}
    for name, mask in {
        "below_40pct": p < 0.4,
        "40_to_50pct": (p >= 0.4) & (p <= 0.5),
        "above_50pct": p > 0.5,
    }.items():
        selected = mask & valid & (direction != 0)
        if selected.any():
            counts[name] = [int(selected.sum()), float((direction[selected] > 0).mean())]
    return counts


def gate_inputs(anchor, meta, rows, ends, owners, old_rank, base_z, old_z):
    pos = rows["candidate_position"]
    order, new_rank = rank(anchor, rows["item_id"], owners, pos)
    head = order[ends[:-1]]
    # Best old candidate among the new model's first ten, including the incumbent.
    priority = np.where(new_rank <= 10, old_rank, np.iinfo(np.int32).max)
    challenger = np.lexsort((rows["item_id"], priority, owners))[ends[:-1]]
    gap = lambda x: x[challenger] - x[head]
    x = np.column_stack(
        [
            np.log(new_rank[challenger]),
            np.log(old_rank[head]),
            np.log(old_rank[challenger]),
            gap(old_z),
            gap(base_z),
            gap(rows["recent10_max_cosine"]),
            gap(rows["user_item_cosine"]),
            rows["category_id"][head] == rows["category_id"][challenger],
            np.log1p(meta["history_length"]),
            np.log1p(meta["candidate_count"]),
            meta["missing_user"],
        ]
    )
    ties = lambda idx: np.add.reduceat((anchor == anchor[idx][owners]).astype(int), ends[:-1]) > 1
    ok = (head != challenger) & ~ties(head) & ~ties(challenger)
    return head, challenger, new_rank, x, ok


def run_gate(anchor, training, meta, rows, ends, owners, discount, ideal, old_rank, base_z, old_z):
    h, c, ranks, x, eligible = gate_inputs(
        anchor, meta, rows, ends, owners, old_rank, base_z, old_z
    )
    y = rows["target"].astype(int)
    direction = y[c] - y[h]
    value = (1 - discount[ranks[c] - 1]) / np.maximum(ideal, 1)
    days = (meta["timestamp"].astype("int64") + 10800) // 86400
    major = [d for d in np.unique(days) if (days == d).sum() >= 100]
    user = meta["user_id"]
    observations = {}
    for fit_day, eval_day in [major, major[::-1]]:
        valid = days == eval_day
        train_mask = (days == fit_day) & ~np.isin(user, np.unique(user[valid & (user != 0)]))
        tx, td, tw, tok = training
        fit = train_mask & tok & (td != 0)
        model = make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=500))
        w = tw[fit] / tw[fit].mean()
        model.fit(tx[fit], td[fit] > 0, logisticregression__sample_weight=w)
        p = model.predict_proba(x)[:, 1]
        swap = (p > 0.5) & eligible
        delta = swap * direction * value
        # Recompute the entire official metric to validate the analytic gain.
        patched = anchor.copy()
        patched[h[swap]], patched[c[swap]] = anchor[c[swap]], anchor[h[swap]]
        original = ndcg(anchor, y, owners, ends, rows["candidate_position"], discount, ideal)
        changed = ndcg(patched, y, owners, ends, rows["candidate_position"], discount, ideal)
        assert np.max(np.abs(changed - original - delta)) < 1e-10
        local = swap & valid
        observations[str(eval_day)] = {
            "fit_day": int(fit_day),
            "n_feeds": int(valid.sum()),
            "train_labelled_pairs": int(fit.sum()),
            "eligible": int((eligible & valid).sum()),
            "swaps": int(local.sum()),
            "rescues": int((local & (direction > 0)).sum()),
            "harm": int((local & (direction < 0)).sum()),
            "delta_all_feeds": float(delta[valid].mean()),
            "ci95": cluster_interval(delta[valid], user[valid], meta["feed_id"][valid]),
            "oracle_gain": float((np.maximum(direction, 0) * value * eligible)[valid].mean()),
            "wins_every_eligible": int((valid & eligible & (direction > 0)).sum()),
            "losses_every_eligible": int((valid & eligible & (direction < 0)).sum()),
            "calibration_unweighted_unique_click": bin_summary(p, eligible & valid, direction),
            "baseline": float(original[valid].mean()),
            "model": float(changed[valid].mean()),
        }
    return observations, ranks


def shared_misses(rows, ends, new_rank, old_rank, meta, matrix=None, names=()):
    cat = rows["category_id"]
    y = rows["target"]
    kin = rows["recent10_max_cosine"]
    user_sim = rows["user_item_cosine"]
    days = (meta["timestamp"].astype("int64") + 10800) // 86400
    metrics = {"recent10_cosine": kin, "user_cosine": user_sim}
    for name in ("f1", "f2", "f3", "f4", "f5", "h8_nearest", "h8_category_share"):
        if name in names:
            metrics[name] = matrix[:, names.index(name)]
    records = []
    auc = []
    for k, (a, b) in enumerate(zip(ends[:-1], ends[1:])):
        s = slice(a, b)
        nc, oc = new_rank[s], old_rank[s]
        cc = cat[s]
        missed = (nc > 10) & (oc > 10)
        selected = np.flatnonzero((y[s] == 1) & missed)
        top = cc[nc <= 10]
        clicks = np.flatnonzero(y[s])
        for j in clicks:
            is_miss = bool(missed[j])
            records.append(
                (
                    days[k],
                    k,
                    b - a,
                    is_miss,
                    nc[j] > 30 and oc[j] > 30,
                    bool(cc[j] != 0 and cc[j] in top),
                    cc[j] != 0,
                    int((cc == cc[j]).sum()),
                )
            )
        for j in selected:
            rivals = np.flatnonzero((cc == cc[j]) & missed & (y[s] == 0))
            if not len(rivals) or cc[j] == 0:
                continue
            pair = []
            for values in metrics.values():
                v = values[a + j]
                others = values[a + rivals]
                pair.append(float(((others < v).sum() + 0.5 * (others == v).sum()) / len(others)))
            auc.append((days[k], pair))
    rec = np.array(records)
    result = {}
    for label, inc in {
        "all": np.ones(len(rec), bool),
        "length_lt100": rec[:, 2] < 100,
        "length_ge100": rec[:, 2] >= 100,
    }.items():
        missed = inc & rec[:, 3].astype(bool)
        ident = missed & rec[:, 6].astype(bool)
        data = rec[ident]
        chance = hypergeom.sf(0, data[:, 2] - 1, data[:, 7] - 1, np.minimum(10, data[:, 2] - 1))
        result[label] = {
            "clicks": int(inc.sum()),
            "both_out10": int(missed.sum()),
            "both_out30": int(rec[inc, 4].sum()),
            "missed_known_category": int(ident.sum()),
            "category_hits_top10": float(data[:, 5].mean()),
            "category_hits_random10_other_items": float(chance.mean()),
        }
    adays = np.array([d for d, _ in auc])
    vals = np.array([v for _, v in auc])
    result["percentile_among_same_category_double_miss_negatives"] = {
        str(int(day)): {
            "clicks": int((adays == day).sum()),
            **dict(zip(metrics, vals[adays == day].mean(0))),
        }
        for day in np.unique(adays)
        if (adays == day).sum() >= 100
    }
    return result


def main(use_champion):
    meta, rows, ends, owners, base, ft = load_arrays()
    old_z = normalized(rows["score"], ends)
    base_z = normalized(base, ends)
    single = 0.5 * (normalized(base_z, ends) + normalized(normalized(ft, ends), ends))
    pos = rows["candidate_position"]
    _, old_rank = rank(old_z, rows["item_id"], owners, pos)
    discount = 1 / np.log2(np.arange(np.diff(ends).max()) + 2)
    clicks = np.add.reduceat(rows["target"].astype(int), ends[:-1])
    ideal = np.r_[0.0, np.cumsum(discount)][clicks]
    assert (
        abs(ndcg(single, rows["target"], owners, ends, pos, discount, ideal).mean() - 0.39522103317)
        < 2e-7
    )
    h, c, r, x, ok = gate_inputs(base_z, meta, rows, ends, owners, old_rank, base_z, old_z)
    training = (
        x,
        rows["target"][c].astype(int) - rows["target"][h],
        (1 - discount[r[c] - 1]) / np.maximum(ideal, 1),
        ok,
    )
    anchors = {"train_only": base_z, "single": single}
    matrix, names = None, []
    if use_champion:
        archive = np.load(WORK / "champ.npz")
        assert np.array_equal(archive["item"], rows["item_id"]) and np.array_equal(
            archive["feed"], meta["feed_id"]
        )
        anchors["residual"] = archive["score"]
        assert (
            abs(
                ndcg(anchors["residual"], rows["target"], owners, ends, pos, discount, ideal).mean()
                - 0.395546662075
            )
            < 2e-7
        )
        matrix = np.load(WORK / "val_features.npy", mmap_mode="r")
        names = json.loads((WORK / "val_features.json").read_text())
    results = {}
    for name, scores in anchors.items():
        results[name], new_rank = run_gate(
            scores, training, meta, rows, ends, owners, discount, ideal, old_rank, base_z, old_z
        )
    results["misses_anchor"] = name
    results["shared_errors"] = shared_misses(rows, ends, new_rank, old_rank, meta, matrix, names)
    print(json.dumps(results, allow_nan=False), flush=True)


if __name__ == "__main__":
    import sys

    main("--champion" in sys.argv)
