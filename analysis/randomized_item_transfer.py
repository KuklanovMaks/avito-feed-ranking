"""Measure transfer of item-level click residuals across two randomized days."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from legacy_challenger_audit import cluster_interval, ndcg


def grouped(values, starts, owner):
    center = np.add.reduceat(values, starts) / np.bincount(owner)
    diff = values - center[owner]
    scale = np.sqrt(np.add.reduceat(diff**2, starts) / np.bincount(owner))
    return diff / np.maximum(scale[owner], 1e-9)


def fit_expected(z, labels, starts, owner, train):
    counts = np.add.reduceat(labels, starts)
    centered = z - np.maximum.reduceat(z, starts)[owner]
    low, high = 0.0, 8.0
    for _ in range(25):
        beta = (low + high) / 2
        ex = np.exp(beta * centered)
        p = ex / np.add.reduceat(ex, starts)[owner]
        if ((p * counts[owner] - labels) * centered)[train].sum() > 0:
            high = beta
        else:
            low = beta
    return beta, p * counts[owner]


def main(scores, submission):
    data = pq.read_table(scores)
    row = {k: data[k].to_numpy() for k in data.column_names}
    feed, owner = np.unique(row["feed_id"], return_inverse=True)
    order = np.argsort(owner, kind="stable")
    owner = owner[order]
    row = {k: v[order] for k, v in row.items()}
    sizes = np.bincount(owner)
    ends = np.r_[0, sizes.cumsum()]
    starts = ends[:-1]
    pos = np.arange(len(owner)) - starts[owner]
    user = row["user_id"][starts]
    days = (row["timestamp"][starts] + 10800) // 86400
    main_days = [day for day in np.unique(days) if (days == day).sum() > 100]
    early, late = main_days
    evaluation = days == late
    blocked = np.unique(user[evaluation & (user != 0)])
    train = ((days == early) & ~np.isin(user, blocked))[owner]
    labels = row["target"].astype(float)
    disc = 1 / np.log2(np.arange(sizes.max()) + 2)
    discount_sum = np.r_[0.0, np.cumsum(disc)]
    positives = np.add.reduceat(labels, starts).astype(int)
    ideal = discount_sum[positives]
    random_dcg = positives * discount_sum[sizes] / sizes
    random_ndcg = np.divide(random_dcg, ideal, out=np.ones_like(random_dcg), where=ideal > 0)

    def metric(score):
        return ndcg(score, labels, owner, ends, pos, disc, ideal)

    base = grouped(row["base_score"].astype(float), starts, owner)
    beta, expected = fit_expected(base, labels, starts, owner, train)
    item, idx = np.unique(row["item_id"], return_inverse=True)
    train_valid = train & (item[idx] > 0)
    counts = np.bincount(idx[train_valid], minlength=len(item))
    obs = np.bincount(idx[train_valid], weights=labels[train_valid], minlength=len(item))
    exp = np.bincount(idx[train_valid], weights=expected[train_valid], minlength=len(item))
    # One prespecified Gamma-Poisson prior: five expected clicks at unit relative rate.
    adjustment = np.log((obs + 5.0) / (exp + 5.0))
    incumbent = row["residual_score"].astype(float)
    score = beta * grouped(incumbent, starts, owner)
    before = metric(incumbent)
    after = metric(score + adjustment[idx])
    delta = after - before
    repeated = counts[idx] > 0
    past_click = obs[idx] > 0
    cold = row["train_unseen"].astype(bool)
    long = sizes >= 100
    sort = np.lexsort((labels, -incumbent, owner))
    rank = np.empty(len(sort), dtype=int)
    rank[sort] = pos + 1
    slices = {}
    for name, mask in {
        "all": evaluation,
        "long": evaluation & long,
        "short": evaluation & ~long,
    }.items():
        selected = mask[owner]
        clicked = selected & (labels > 0)
        missed = clicked & (rank > 10)
        slices[name] = {
            "feeds": int(mask.sum()),
            "baseline": float(before[mask].mean()),
            "uniform_random_ndcg": float(random_ndcg[mask].mean()),
            "corrected": float(after[mask].mean()),
            "delta": float(delta[mask].mean()),
            "ci95": cluster_interval(delta[mask], user[mask], feed[mask]),
            "clicks": int(clicked.sum()),
            "missed_top10": int(missed.sum()),
            "missed_below30": int((clicked & (rank > 30)).sum()),
            "missed_train_unseen": int((missed & cold).sum()),
            "prior_day_item_seen_fraction": float(repeated[selected].mean()),
            "missed_item_seen_earlier": int((missed & repeated).sum()),
            "missed_item_clicked_earlier": int((missed & past_click).sum()),
        }
    test = pq.read_table(submission, columns=["feed_id", "item_id"])
    _, test_sizes = np.unique(test["feed_id"].to_numpy(), return_counts=True)
    test_items = test["item_id"].to_numpy()
    source_clicks = np.unique(row["item_id"][(labels > 0) & (row["item_id"] > 0)])
    test_share = float((test_sizes >= 100).mean())
    return {
        "full_val_incumbent": float(before.mean()),
        "source_feeds": int(train[starts].sum()),
        "fitted_base_inverse_temperature": beta,
        "prior_expected_clicks": 5,
        "late_day": slices,
        "long_share_full_val": float(long.mean()),
        "test_feeds": len(test_sizes),
        "long_share_full_test": test_share,
        "test_candidate_fraction_clicked_on_val": float(np.isin(test_items, source_clicks).mean()),
        "required_long_delta_at_test_mix": (0.4 - 0.3905053647874654) / test_share,
        "scope": "Full test size mix only. The public subset and its outcomes are unknown.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("submission", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = main(args.scores, args.submission)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
