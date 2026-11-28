"""Observable candidate, history, competitor and past-exposure features."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FIELDS = tuple(f"f{i}" for i in range(1, 6))
WINDOWS = (8, 32, 128, 256)


def ranks(x):
    ordered = np.sort(x)
    left = np.searchsorted(ordered, x, side="left")
    right = np.searchsorted(ordered, x, side="right")
    return (left + right - 1) / (2 * max(1, len(x) - 1))


def zscore(x):
    x = np.asarray(x, dtype=np.float32)
    return (x - x.mean()) / (x.std() + 1e-9)


def unit_vectors(bank, indices):
    indices = np.asarray(indices, dtype=np.int64)
    raw = bank[np.maximum(indices, 0)].astype(np.float32)
    norm = np.linalg.norm(raw, axis=-1)
    valid = (indices >= 0) & (norm > 0)
    return raw / np.maximum(norm[:, None], 1) * valid[:, None], norm * valid, valid


def history_features(row, category, vectors, valid, bank):
    hist_category = np.asarray(row["history__category_id"])
    hist_type = np.asarray(row["history__event_type"])
    hist_source = np.asarray(row["history__event_source"])
    history, _, hvalid = unit_vectors(bank, row["history__item_id__embedding_idx"])
    sim = vectors @ history.T
    similar_category = (category[:, None] == hist_category) & (category[:, None] > 0)
    out = {"hist_length": len(history), "candidate_norm_valid": valid}
    for window in WINDOWS:
        size = min(window, len(history))
        same = similar_category[:, :size]
        sims = sim[:, :size]
        usable = valid[:, None] & hvalid[:size]
        count = same.sum(1)
        out[f"h{window}_category_share"] = count / max(size, 1)
        out[f"h{window}_valid_photos"] = usable.sum(1)
        out[f"h{window}_nearest"] = np.where(usable, sims, -2).max(1, initial=-2)
        out[f"h{window}_mean"] = (sims * usable).sum(1) / np.maximum(usable.sum(1), 1)
        out[f"h{window}_same_nearest"] = np.where(same & usable, sims, -2).max(1, initial=-2)
        if size:
            best = np.argmax(np.where(usable, sims, -2), axis=1)
            out[f"h{window}_nearest_ordinal"] = np.where(usable.any(1), best, -1)
            out[f"h{window}_nearest_event"] = np.where(usable.any(1), hist_type[best], -1)
            out[f"h{window}_nearest_source"] = np.where(usable.any(1), hist_source[best], -1)
        else:
            for key in ("ordinal", "event", "source"):
                out[f"h{window}_nearest_{key}"] = -1
    for window in (8, 32, 128):
        for key in ("nearest", "category_share", "same_nearest"):
            out[f"h{window}_{key}_minus_full"] = out[f"h{window}_{key}"] - out[f"h256_{key}"]
    for window in (8, 32):
        weight = np.exp2(-np.arange(len(history)) / window)
        out[f"decay{window}_category"] = similar_category @ weight / max(weight.sum(), 1)
        usable = valid[:, None] & hvalid
        out[f"decay{window}_photo_cos"] = (
            (sim * usable) @ weight / np.maximum(usable @ weight, 1e-8)
        )
    for attr, codes, n_codes in (("event", hist_type, 11), ("source", hist_source, 31)):
        for value in range(n_codes):
            selected = codes == value
            count = similar_category[:, selected].sum(1)
            out[f"category_{attr}_{value}_share"] = count / np.maximum(similar_category.sum(1), 1)
            if attr == "event":
                usable = valid[:, None] & hvalid[selected]
                out[f"{attr}_{value}_nearest"] = np.where(usable, sim[:, selected], -2).max(
                    1, initial=-2
                )
    return out


def candidate_features(row, bank, neural, old_tree, prior):
    category = np.asarray(row["category_id"])
    items = np.asarray(row["item_id"])
    m = len(items)
    vec, norm, valid = unit_vectors(bank, row["item_id__embedding_idx"])
    user = np.asarray(row["user_embedding"], dtype=np.float32)
    similarity = vec @ (user / max(np.linalg.norm(user), 1))
    features = {
        "category": category,
        "feed_size": m,
        "candidate_norm": norm,
        "user_norm": np.linalg.norm(user),
        "old_tree": old_tree,
        "tree_minus_base_z": zscore(old_tree) - zscore(neural),
        "leader_margin": neural.max() - neural,
        "feed_top_margin": np.ptp(np.sort(neural)[-2:]),
        "base_std": neural.std(),
        "user_known": int(row["user_id"] > 0),
    }
    unique, group, counts = np.unique(category, return_inverse=True, return_counts=True)
    features["category_fraction"] = counts[group] / m
    fields = {name: np.asarray(row[name], dtype=np.float32) for name in FIELDS}
    base_rank = ranks(neural)
    for name, values in {**fields, "personal_cos": similarity, "nn": neural}.items():
        pct = ranks(values)
        centered = np.empty(m)
        local_rank = np.empty(m)
        local_gap = np.empty(m)
        for k in range(len(unique)):
            selected = group == k
            local = values[selected]
            centered[selected] = local - local.mean()
            local_rank[selected] = ranks(local)
            local_gap[selected] = local.max() - local
        features.update(
            {
                name: values,
                f"{name}_pct": pct,
                f"{name}_z": zscore(values),
                f"{name}_cat_center": centered,
                f"{name}_cat_pct": local_rank,
                f"{name}_cat_leader_gap": local_gap,
            }
        )
        if name in FIELDS:
            features[f"{name}_minus_nn_rank"] = pct - base_rank
            _, codes, freq = np.unique(values, return_inverse=True, return_counts=True)
            features[f"{name}_value_frequency"] = freq[codes] / m
            features[f"{name}_distinct_fraction"] = len(freq) / m
    for a, b in (("f1", "f3"), ("f1", "f2"), ("f3", "f2"), ("f4", "f5")):
        features[f"{a}_{b}_rank_gap"] = features[a + "_pct"] - features[b + "_pct"]
    pair = vec @ vec.T
    available = valid[:, None] & valid[None, :]
    np.fill_diagonal(available, False)
    other = np.where(available, pair, -2)
    near = np.argmax(other, axis=1)
    features["competitor_max_cos"] = other.max(1)
    features["competitor_mean_cos"] = (pair * available).sum(1) / np.maximum(available.sum(1), 1)
    features["competitor_count_cos80"] = ((pair >= 0.8) & available).sum(1)
    features["competitor_count_cos95"] = ((pair >= 0.95) & available).sum(1)
    for name, x in {"nn": neural, **fields}.items():
        features[name + "_minus_nearest_rival"] = np.where(available.any(1), x - x[near], 0)
    features.update(history_features(row, category, vec, valid, bank))
    features.update(prior.lookup(items, row["timestamp"], fields))
    features["f5_shrunk_by_support"] = fields["f5"] * features["reliability"]
    return features


class ItemPrior:
    """Train-only item exposure and response, stratified by displayed position."""

    def __init__(self, wanted):
        self.keys = pd.Index(np.unique(wanted[wanted > 0]))
        n = len(self.keys)
        self.by_pos = np.zeros((n, 9), np.int32)
        self.pos_click = np.zeros(9, np.float64)
        self.pos_n = np.zeros(9, np.float64)
        self.click = np.zeros(n, np.int32)
        self.recent_n = np.zeros(n, np.int32)
        self.recent_click = np.zeros(n, np.int32)
        self.first = np.full(n, np.iinfo(np.int32).max, np.int32)
        self.last = np.zeros(n, np.int32)
        self.field_sum = np.zeros((5, n), np.float64)
        self.maximum = 0

    def scan(self, shards, min_eval_time):
        cols = ["item_id", "pos", "target", "timestamp", *FIELDS]
        # Decode one scalar timestamp column first to anchor the train window.
        self.maximum = max(
            pq.read_table(f, columns=["timestamp"])["timestamp"].to_numpy().max() for f in shards
        )
        if self.maximum >= min_eval_time:
            raise ValueError("Train overlaps the evaluation period")
        for i, file in enumerate(shards):
            table = pq.read_table(file, columns=cols).combine_chunks()

            def flat(name, shard=table):
                return shard[name].chunk(0).values.to_numpy(zero_copy_only=False)

            ids = flat("item_id")
            offsets = table["item_id"].chunk(0).offsets.to_numpy()
            t = np.repeat(table["timestamp"].to_numpy(), np.diff(offsets))
            pos = np.searchsorted([1, 3, 5, 10, 20, 40, 80, 160], flat("pos"), side="right")
            y = flat("target")
            self.pos_click += np.bincount(pos, weights=y, minlength=9)
            self.pos_n += np.bincount(pos, minlength=9)
            ix = self.keys.get_indexer(ids)
            keep = ix >= 0
            ix, t = ix[keep], t[keep]
            np.add.at(self.by_pos, (ix, pos[keep]), 1)
            np.add.at(self.click, ix, y[keep])
            recent = t >= self.maximum - 3 * 86400
            np.add.at(self.recent_n, ix[recent], 1)
            np.add.at(self.recent_click, ix[recent], y[keep][recent])
            np.minimum.at(self.first, ix, t)
            np.maximum.at(self.last, ix, t)
            for j, name in enumerate(FIELDS):
                np.add.at(self.field_sum[j], ix, flat(name)[keep])
            if (i + 1) % 128 == 0:
                print(
                    f"Position-adjusted item statistics: {i + 1}/{len(shards)}",
                    flush=True,
                )
        self.n = self.by_pos.sum(1)
        self.expected = self.by_pos @ ((self.pos_click + 1) / (self.pos_n + 2))

    def lookup(self, ids, timestamp, fields):
        ix = self.keys.get_indexer(np.asarray(ids, dtype=self.keys.dtype))
        known = (ix >= 0) & (self.n[ix] > 0)
        n = np.where(known, self.n[ix], 0)
        y = np.where(known, self.click[ix], 0)
        expected = np.where(known, self.expected[ix], 0)
        recent = np.where(known, self.recent_n[ix], 0)
        rate = (self.pos_click.sum() + 1) / (self.pos_n.sum() + 2)
        out = {
            "train_seen": known,
            "log_exposure": np.log1p(n),
            "log_clicks": np.log1p(y),
            "reliability": n / (n + 20),
            "smoothed_ctr": (y + 20 * rate) / (n + 20),
            "position_adjusted_lift": np.log((y + 1) / (expected + 1)),
            "log_expected_clicks": np.log1p(expected),
            "recent_support_fraction": recent / np.maximum(n, 1),
            "recent_ctr": (np.where(known, self.recent_click[ix], 0) + 20 * rate) / (recent + 20),
            "hours_from_first": np.where(
                known, (timestamp - self.first[ix].astype(float)) / 3600, -1
            ),
            "hours_from_last": np.where(
                known, (timestamp - self.last[ix].astype(float)) / 3600, -1
            ),
        }
        for j, name in enumerate(FIELDS):
            out[name + "_minus_train_item_mean"] = np.where(
                known, fields[name] - self.field_sum[j, ix] / np.maximum(n, 1), 0
            )
        return out
