"""Paired temporal test of a cutoff loss, followed by a conditional all-label refit."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


PROJECT = Path("/content/drive/MyDrive/avito_ml_2026")
PARENT = PROJECT / "runs/baseline_opus_aeb69b77/compact"
AUDIT = PROJECT / "reports/shared_error_audit_20261125/avito_validation_scores.parquet"
OUT = PROJECT / "runs/cutoff_adaptation_v1"
MEMBER = "w5_e10_base_s951"
SEED = 952
PAIR_WEIGHT = 0.15


def cutoff_loss(scores, labels, mask, ranks):
    """Average pairs within each feed, then use the same feed denominator as CE."""
    scores = scores.float()
    click = (labels > 0) & mask
    missed = click & (ranks > 10) & (mask.sum(1, keepdim=True) >= 100)
    places = torch.arange(6, 11, device=scores.device)
    rivals = (ranks[:, :, None] == places) & (mask & ~click)[:, :, None]
    rival_scores = (scores[:, :, None] * rivals).sum(1)
    pairs = missed[:, :, None] & rivals.any(1)[:, None, :]
    loss = F.softplus(rival_scores[:, None, :] - scores[:, :, None])
    per_feed = (loss * pairs).sum((1, 2)) / pairs.sum((1, 2)).clamp_min(1)
    return per_feed.sum() / click.any(1).sum().clamp_min(1)


def ranks(scores, items, sizes):
    """Return 1-based ordinal ranks, resolving ties by item ID."""
    owner = np.repeat(np.arange(len(sizes)), sizes)
    order = np.lexsort((items, -scores, owner))
    result = np.empty(len(scores), np.int32)
    result[order] = np.arange(len(scores)) - np.repeat(np.cumsum(sizes) - sizes, sizes) + 1
    return result


def blend_ranks(first, second, items, sizes):
    """Equal rank average; the incumbent gets precedence in an exact tie."""
    a = ranks(first, items, sizes)
    b = ranks(second, items, sizes)
    combined = (a + b).astype(np.int64) * (int(sizes.max()) + 1) + a
    return -ranks(-combined, items, sizes).astype(np.float32)


def write_json(name, data):
    file = OUT / name
    temp = file.with_suffix(".partial.json")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(file)


def fit(label, ckpt, val, ids, recipe, rank_gpu, weight, parent_hash):
    from avito_ranker.model import build_ranker, read_checkpoint, save_checkpoint
    from avito_ranker.training import finetune as ft_module
    from avito_ranker.training.loss import mean_listwise_loss

    args = {
        "parent": parent_hash,
        "seed": SEED,
        "weight": weight,
        "recipe": asdict(recipe),
        "feeds": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    dest = OUT / (label + ".pt")
    if dest.is_file():
        saved = read_checkpoint(dest)
        if saved.info != args:
            raise ValueError(f"Different configuration in {dest}")
        return build_ranker(saved).to(val.device)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = build_ranker(ckpt, n_finetune_extras=val.finetune_extras.shape[1]).to(val.device)
    model.use_validation_domain()
    model.train()
    opt = ft_module._optimizer(model, recipe)
    steps = len(val.plan_batches(ids, recipe.max_candidates, recipe.max_feeds))
    ema_start = int(recipe.ema_start_epoch * steps)
    avg = None
    step = 0
    for epoch in range(recipe.epochs):
        epoch_pair = torch.zeros((), device=val.device)
        for batch_ids in ft_module._epoch_batches(val, ids, recipe, rng):
            lr = ft_module.learning_rate(step, steps * recipe.epochs, recipe)
            for group in opt.param_groups:
                group["lr"] = group["lr_multiplier"] * lr
            batch = val.gather(batch_ids)
            dense = model.dense_features(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                scores = model(batch, dense)
            loss = mean_listwise_loss(scores, batch.target, batch.candidate_mask)
            if weight:
                extra = cutoff_loss(
                    scores, batch.target, batch.candidate_mask, rank_gpu[batch.candidate_row]
                )
                loss = loss + weight * extra
                epoch_pair += extra.detach()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), recipe.gradient_clip, error_if_nonfinite=True
            )
            opt.step()
            if step >= ema_start:
                if avg is None:
                    avg = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(recipe.ema_decay))
                avg.update_parameters(model)
            step += 1
        print(
            label,
            "epoch",
            epoch + 1,
            "step",
            step,
            "mean_pair",
            float(epoch_pair) / steps,
            flush=True,
        )
    trained = avg.module
    temp = dest.with_suffix(".partial.pt")
    save_checkpoint(temp, trained, **args)
    temp.replace(dest)
    return trained


def paired_ci(diff, user, feed):
    group = np.where(user != 0, user.astype("int64"), -1 - feed.astype("int64"))
    _, idx = np.unique(group, return_inverse=True)
    count = np.bincount(idx)
    total = np.bincount(idx, weights=diff)
    rng = np.random.default_rng(2511)
    means = []
    for _ in range(1500):
        random_ids = rng.integers(len(count), size=len(count))
        means.append(total[random_ids].sum() / count[random_ids].sum())
    return list(np.quantile(means, [0.025, 0.975]))


def compare(control, candidate, target, items, sizes, user, feed):
    from avito_ranker.metrics import ndcg_per_feed

    offsets = np.cumsum(sizes) - sizes
    quality = lambda s: ndcg_per_feed(s, target, offsets, sizes)
    a, b = quality(control), quality(candidate)
    top_a = ranks(control, items, sizes) <= 10
    top_b = ranks(candidate, items, sizes) <= 10
    long = sizes >= 100
    long_clicks = np.repeat(long, sizes) & (target > 0)
    d = b - a
    return {
        "baseline": float(a.mean()),
        "candidate": float(b.mean()),
        "delta": float(d.mean()),
        "long_delta": float(d[long].mean()),
        "short_delta": float(d[~long].mean()),
        "ci95": paired_ci(d, user, feed),
        "long_clicks": int(long_clicks.sum()),
        "rescues": int((long_clicks & top_b & ~top_a).sum()),
        "displaced": int((long_clicks & top_a & ~top_b).sum()),
    }


def run():
    from avito_ranker.data.flatten import read_feeds, read_flat
    from avito_ranker.features.names import FINETUNE_EXTRAS
    from avito_ranker.model import read_checkpoint
    from avito_ranker.training.finetune import load_finetune_recipe, load_finetune_splits
    from avito_ranker.training.predict import predict, tf32_matmul

    OUT.mkdir(exist_ok=True, parents=True)
    parent_file = PARENT / "runs/checkpoints" / (MEMBER + ".pt")
    parent_hash = hashlib.sha256(parent_file.read_bytes()).hexdigest()
    ckpt = read_checkpoint(parent_file)
    extras = [s for s in FINETUNE_EXTRAS if not s.startswith("pre_")]
    val, test = load_finetune_splits(ckpt.config.view, "cuda:0", extras)
    recipe = load_finetune_recipe()
    meta = read_feeds("val")
    feed, user = meta["feed_id"].to_numpy(), val.user_ids
    days = (meta["timestamp"].to_numpy().astype("int64") + 10800) // 86400
    held = np.flatnonzero(days == 20720)
    train = np.flatnonzero((days == 20718) & ~np.isin(user, np.unique(user[held][user[held] != 0])))
    sizes = val.feed_sizes
    items = np.asarray(read_flat("val", "cand_item_id"))
    archive = pq.read_table(AUDIT)
    arr = lambda key: archive[key].to_numpy()
    base_path = PARENT / "runs/predictions" / ("nn_" + MEMBER + "_trainonly_val.npy")
    base = np.load(base_path)
    if not (
        np.array_equal(arr("feed_id"), np.repeat(feed, sizes))
        and np.array_equal(arr("item_id"), items)
        and np.array_equal(arr("target"), val.targets)
        and np.array_equal(base, arr("base_score"))
        and len(held) == 6878
        and len(train) > 0
    ):
        raise ValueError("Archived scores and split do not align")
    frozen = torch.from_numpy(ranks(base, items, sizes)).to(val.device)
    rows = np.repeat(days == 20720, sizes)
    hi, hy, hn = items[rows], val.targets[rows], sizes[held]
    champ = arr("residual_score")[rows]
    print("Temporal experiment", len(train), len(held), "feeds; recipe", asdict(recipe), flush=True)
    with tf32_matmul(True):
        arms = {}
        for label, weight in (("ce", 0.0), ("cutoff", PAIR_WEIGHT)):
            model = fit(label, ckpt, val, train, recipe, frozen, weight, parent_hash)
            arms[label] = predict(model, val, held)[rows]
            del model
        compare_here = lambda a, b: compare(a, b, hy, hi, hn, user[held], feed[held])
        direct = compare_here(arms["ce"], arms["cutoff"])
        mixed_ce = blend_ranks(champ, arms["ce"], hi, hn)
        mixed_pair = blend_ranks(champ, arms["cutoff"], hi, hn)
        mixed = compare_here(champ, mixed_pair)
        matched = compare_here(mixed_ce, mixed_pair)
        promote = (
            direct["delta"] > 0
            and direct["rescues"] > direct["displaced"]
            and mixed["delta"] > 0
            and matched["delta"] > 0
            and mixed["rescues"] > mixed["displaced"]
        )
        report = {
            "train_feeds": len(train),
            "heldout_feeds": len(held),
            "pair_weight": PAIR_WEIGHT,
            "control_vs_cutoff": direct,
            "incumbent_vs_blend": mixed,
            "matched_blends": matched,
            "incumbent_vs_control_blend": compare_here(champ, mixed_ce),
            "promote": bool(promote),
        }
        write_json("temporal.json", report)
        print("TEMPORAL", json.dumps(report), flush=True)
        if not promote:
            print("FINAL incumbent residual_catboost.parquet", flush=True)
            return
        fitted = fit(
            "all_cutoff",
            ckpt,
            val,
            np.arange(val.n_feeds),
            recipe,
            frozen,
            PAIR_WEIGHT,
            parent_hash,
        )
        new = predict(fitted, test)
    import pandas as pd

    titems = np.asarray(read_flat("test", "cand_item_id"))
    tf = read_feeds("test")["feed_id"].to_numpy()
    keys = pd.DataFrame({"feed_id": np.repeat(tf, test.feed_sizes), "item_id": titems})
    incumbent = pd.read_parquet(PROJECT / "runs/residual_catboost_v1/residual_catboost.parquet")
    aligned = keys.merge(
        incumbent, how="left", on=["feed_id", "item_id"], validate="one_to_one", sort=False
    )
    if (
        len(aligned) != len(incumbent)
        or len(aligned) != 2_904_806
        or not np.isfinite(aligned.score).all()
        or not np.isfinite(new).all()
    ):
        raise ValueError("Incomplete test keys or scores")
    keys["score"] = blend_ranks(aligned.score.to_numpy(), new, titems, test.feed_sizes)
    file = OUT / "cutoff_residual_final.parquet"
    tmp = file.with_suffix(".partial.parquet")
    keys.to_parquet(tmp, index=False)
    if not pd.read_parquet(tmp).equals(keys):
        raise ValueError("Export did not round-trip")
    tmp.replace(file)
    write_json(
        "export.json",
        {
            "file": file.name,
            "rows": len(keys),
            "feeds": len(tf),
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        },
    )
    print("FINAL", file, flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    run()
