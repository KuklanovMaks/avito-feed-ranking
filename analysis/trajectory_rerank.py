"""Calibrate frozen next-action scores and audit transfer on an untouched later day."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import ndtri
from threadpoolctl import threadpool_limits

from legacy_challenger_audit import cluster_interval, ndcg


def aligned(anchor, signals, context=False, supervised=False, semantic=False, exposure=False):
    keys = ["feed_id", "item_id"]
    extra = pd.read_parquet(signals)
    if context:
        other = pd.read_parquet(signals.with_name(signals.name.replace("_trajectory", "_context")))
        if not extra[keys].equals(other[keys]):
            raise ValueError("Different candidate order in trajectory context")
        extra = pd.concat([extra, other.drop(columns=keys)], axis=1)
    if supervised:
        supervised_scores = pd.read_parquet(
            signals.with_name(signals.name.replace("_trajectory", "_supervised"))
        )
        extra = extra.merge(
            supervised_scores, on=keys, how="inner", validate="one_to_one", sort=False
        )
    if semantic:
        semantic_scores = pd.read_parquet(
            signals.with_name(signals.name.replace("_trajectory", "_semantic"))
        )
        extra = extra.merge(
            semantic_scores, on=keys, how="inner", validate="one_to_one", sort=False
        )
    if exposure:
        transfer = pd.read_parquet(
            signals.with_name(signals.name.replace("_trajectory", "_exposure"))
        )
        extra = extra.merge(transfer, on=keys, how="inner", validate="one_to_one", sort=False)
    if anchor.duplicated(keys).any() or extra.duplicated(keys).any() or len(anchor) != len(extra):
        raise ValueError("Duplicate or missing candidate keys")
    frame = anchor.merge(extra, on=keys, how="left", validate="one_to_one", sort=False)
    if frame[["next_open", "next_any"]].isna().any().any():
        raise ValueError("Unmatched trajectory scores")
    return frame.sort_values(keys, ignore_index=True)


class Slates:
    def __init__(self, frame):
        self.frame = frame
        f = frame.feed_id.to_numpy()
        self.start = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
        self.end = np.r_[self.start, len(f)]
        self.size = np.diff(self.end)
        self.owner = np.repeat(np.arange(len(self.size)), self.size)
        self.pos = np.arange(len(f)) - self.start[self.owner]
        self.feed = f[self.start]
        self.features = self.make_features()

    def percentile_logits(self, values, midrank=False):
        """A common strictly increasing rank scale for floats on val and ranks on test."""
        owner = self.owner
        order = np.lexsort((self.frame.item_id.to_numpy(), values, owner))
        position = np.empty(len(order), dtype=np.float64)
        if midrank:
            v, group = values[order], owner[order]
            start = np.r_[0, np.flatnonzero((v[1:] != v[:-1]) | (group[1:] != group[:-1])) + 1]
            size = np.diff(np.r_[start, len(order)])
            position[order] = np.repeat(self.pos[start] + (size - 1) / 2, size)
        else:
            position[order] = self.pos
        return ndtri((position + 0.5) / self.size[owner])

    def make_features(self):
        def standardize(name):
            v = self.frame[name].to_numpy(dtype=np.float64)
            v = v - (np.add.reduceat(v, self.start) / self.size)[self.owner]
            sd = np.sqrt(np.add.reduceat(v * v, self.start) / self.size)[self.owner]
            return np.clip(v / np.maximum(sd, 0.03), -4, 4)

        opened, any_item = standardize("next_open"), standardize("next_any")
        long = self.size[self.owner] >= 100
        features = [opened, any_item, opened * long]
        if "return_intent" in self.frame:
            features.extend(standardize(k) for k in ("return_intent", "same_category_intent"))
        if "supervised" in self.frame:
            click = self.percentile_logits(self.frame.supervised.to_numpy(), midrank=True)
            order = self.percentile_logits(self.frame.production.to_numpy(), midrank=True)
            features.extend([click, order, click * long])
        if "semantic_mean" in self.frame:
            for name in ("semantic_mean", "semantic_max", "semantic_prior"):
                features.append(standardize(name))
        return np.column_stack(features)

    def design(self, anchor, exposure):
        if not exposure:
            return self.features
        views = self.frame.prior_views.to_numpy()
        confidence = 1.0 / np.sqrt(1.0 + views)
        cold = (views == 0).astype(float)
        disagreement = (
            self.percentile_logits(self.frame.supervised.to_numpy(), midrank=True) - anchor
        )
        additional = [
            cold,
            disagreement * confidence,
            self.frame.position_lift.to_numpy().clip(-2, 2),
            self.frame.exposure_trend.to_numpy().clip(-2, 2),
        ]
        return np.column_stack([self.features, *additional])

    def fit(self, fit_feeds, exposure=False):
        rows = fit_feeds[self.owner]
        y = self.frame.target.to_numpy(dtype=np.float64)[rows]
        size = self.size[fit_feeds]
        start = np.r_[0, size.cumsum()[:-1]]
        member = np.repeat(np.arange(len(size)), size)
        anchor = self.percentile_logits(self.frame.base_score.to_numpy())
        design = np.column_stack([anchor[rows], self.design(anchor, exposure)[rows]])
        # Each feed has unit weight, including those with multiple targets.
        y /= np.add.reduceat(y, start)[member]

        def objective(w):
            s = design @ w
            s -= np.maximum.reduceat(s, start)[member]
            ex = np.exp(s)
            denom = np.add.reduceat(ex, start)
            loss = (np.log(denom).sum() - y @ s) / len(size)
            grad = design.T @ (ex / denom[member] - y) / len(size)
            ridge = np.r_[0.0, 0.05, 0.05, 0.15, np.full(design.shape[1] - 4, 0.15)]
            if "supervised" in self.frame:
                begin = 4 + 2 * int("return_intent" in self.frame)
                ridge[begin : begin + 3] = (0.035, 0.10, 0.15)
            if exposure:
                ridge[-4:] = (0.30, 0.15, 0.10, 0.20)
            return loss + 0.5 * (ridge * w) @ w, grad + ridge * w

        opt = minimize(
            objective,
            np.r_[1.0, np.zeros(design.shape[1] - 1)],
            jac=True,
            method="L-BFGS-B",
            bounds=[(0.15, 4)] + [(-1, 1)] * (design.shape[1] - 1),
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        return opt.x

    def score(self, anchor, weights):
        anchor = self.percentile_logits(anchor)
        exposure = len(weights) > self.features.shape[1] + 1
        return anchor + 0.5 * (self.design(anchor, exposure) @ weights[1:]) / weights[0]

    def evaluate(self, original, candidate, held):
        y = self.frame.target.to_numpy()
        discount = 1 / np.log2(np.arange(self.size.max()) + 2)
        ideal = np.r_[0.0, np.cumsum(discount)][np.add.reduceat(y.astype(int), self.start)]

        def quality(s):
            return ndcg(s, y, self.owner, self.end, self.pos, discount, ideal)

        def rank(s):
            order = np.lexsort((self.frame.item_id.to_numpy(), -s, self.owner))
            ranks = np.empty(len(s), np.int32)
            ranks[order] = 1 + self.pos
            return ranks

        before, after = quality(original), quality(candidate)
        ra, rb = rank(original), rank(candidate)
        diff = after - before
        user = self.frame.user_id.to_numpy()[self.start]
        output = {}
        for name, subset in (
            ("all", held),
            ("long", held & (self.size >= 100)),
            ("short", held & (self.size < 100)),
        ):
            click = subset[self.owner] & (y > 0)
            output[name] = {
                "feeds": int(subset.sum()),
                "baseline": float(before[subset].mean()),
                "candidate": float(after[subset].mean()),
                "delta": float(diff[subset].mean()),
                "ci95": cluster_interval(diff[subset], user[subset], self.feed[subset]),
                "rescues": int((click & (ra > 10) & (rb <= 10)).sum()),
                "rescues_from_below30": int((click & (ra > 30) & (rb <= 10)).sum()),
                "displaced": int((click & (ra <= 10) & (rb > 10)).sum()),
            }
        return output


def run(args):
    exposure = getattr(args, "exposure", False)
    data = Slates(
        aligned(
            pd.read_parquet(args.audit),
            args.signals / "val_trajectory.parquet",
            args.context,
            args.supervised,
            args.semantic,
            exposure,
        )
    )
    src = data.frame
    user = src.user_id.to_numpy()[data.start]
    day = (src.timestamp.to_numpy()[data.start] + 10800) // 86400
    base, champ = src.base_score.to_numpy(), src.residual_score.to_numpy()
    report = {}
    for name, early, late in (("forward", 20718, 20720), ("reverse", 20720, 20718)):
        held = day == late
        fit = (day == early) & ~np.isin(user, user[held & (user != 0)])
        w = data.fit(fit, exposure)
        report[name] = {
            "fit_feeds": int(fit.sum()),
            "weights": w.tolist(),
            "vs_champion": data.evaluate(champ, data.score(champ, w), held),
            "vs_base": data.evaluate(base, data.score(base, w), held),
        }
        if exposure:
            control = data.score(champ, data.fit(fit))
            report[name]["vs_slate"] = data.evaluate(control, data.score(champ, w), held)
    w = data.fit(np.ones(len(day), bool), exposure)
    report["refit_weights"] = w.tolist()
    comparison = "vs_slate" if exposure else "vs_champion"
    a, b = [report[k][comparison]["all"]["delta"] for k in ("forward", "reverse")]
    report["promising"] = a > 0 and (a * 6878 + b * 7542) > 0
    args.out.mkdir(exist_ok=True, parents=True)
    suffix = (
        ("_context" if args.context else "")
        + ("_slate" if args.supervised else "")
        + ("_semantic" if args.semantic else "")
        + ("_exposure" if exposure else "")
    )
    (args.out / f"trajectory{suffix}_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if report["promising"]:
        submission = pd.read_parquet(args.incumbent)
        test = Slates(
            aligned(
                submission,
                args.signals / "test_trajectory.parquet",
                args.context,
                args.supervised,
                args.semantic,
                exposure,
            )
        )
        score = test.score(test.frame.score.to_numpy(), w)
        if len(test.feed) != 28595 or len(score) != 2904806 or not np.isfinite(score).all():
            raise ValueError("Invalid test export")
        result = test.frame[["feed_id", "item_id"]].copy()
        order = np.lexsort((test.frame.item_id.to_numpy(), -score, test.owner))
        ordinal = np.empty(len(order), dtype=np.float32)
        ordinal[order] = test.size[test.owner] - 1 - test.pos
        result["score"] = ordinal
        export = submission[["feed_id", "item_id"]].merge(result, validate="one_to_one", sort=False)
        if not export[["feed_id", "item_id"]].equals(submission[["feed_id", "item_id"]]):
            raise ValueError("Export keys changed")
        dest = args.out / f"residual_trajectory{suffix}.parquet"
        export.to_parquet(dest, index=False)
        if pq.ParquetFile(dest).metadata.num_rows != len(submission):
            raise ValueError("Incomplete saved file")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", action="store_true")
    p.add_argument("--supervised", action="store_true")
    p.add_argument("--semantic", action="store_true")
    p.add_argument("--exposure", action="store_true")
    for key in ("audit", "signals", "incumbent", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    with threadpool_limits(2):
        run(p.parse_args())
