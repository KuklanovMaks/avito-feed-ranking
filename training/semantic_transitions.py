"""Estimate history-to-candidate click lift from original train impressions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from numba import njit
from torch.nn.functional import normalize


N_CENTERS = 1024
FIELDS = ["item_id__embedding_idx", "history__item_id__embedding_idx"]


def embedding_bank(folder):
    folder = folder / "item_embeddings"
    meta = json.loads((folder / "data.meta").read_text())
    return np.memmap(
        folder / "data.memmap", mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"])
    )


def vectors(values):
    return normalize(torch.tensor(np.asarray(values), device="cuda", dtype=torch.float32), dim=1)


def fit_centers(bank):
    rng = np.random.default_rng(261126)
    sample = vectors(bank[np.sort(rng.choice(len(bank), min(len(bank), 100000), replace=False))])
    sample = sample[sample.square().sum(1) > 0.5]
    center = sample[rng.choice(len(sample), N_CENTERS, replace=False)].clone()
    for _ in range(16):
        total = torch.zeros_like(center)
        for part in sample.split(4096):
            total.index_add_(0, (part @ center.T).argmax(1), part)
        center = torch.where(total.norm(dim=1, keepdim=True) > 0, normalize(total, dim=1), center)
    return center


def quantize(bank, centers):
    # Last entry serves as sentinel for embedding index -1.
    codes = np.full(len(bank) + 1, -1, np.int16)
    for start in range(0, len(bank), 8192):
        part = vectors(bank[start : start + 8192])
        code = (part @ centers.T).argmax(1)
        codes[start : start + len(part)] = (
            torch.where(part.square().sum(1) > 0.5, code, -1).cpu().numpy()
        )
    return codes


def flatten(batch, key):
    return batch.column(key).flatten().to_numpy(zero_copy_only=False)


def offsets(batch, key):
    off = batch.column(key).offsets.to_numpy()
    return off - off[0]


@njit
def intents(values):
    result = np.empty(16, np.int16)
    used = 0
    for code in values[:96]:
        if code >= 0 and not np.any(result[:used] == code):
            result[used] = code
            used += 1
            if used == len(result):
                break
    return result[:used]


@njit
def count_choices(hist, hoff, cand, coff, y, pos, positives, controls):
    for q in range(len(coff) - 1):
        lo, hi = coff[q], coff[q + 1]
        recent = intents(hist[hoff[q] : hoff[q + 1]])
        if not len(recent):
            continue
        nclick = max(1, y[lo:hi].sum())
        for i in range(lo, hi):
            if not y[i] or cand[i] < 0:
                continue
            # Nearby displayed non-clicks give positives and controls similar exposure.
            best = np.full(4, 1000000, np.int32)
            other = np.full(4, -1, np.int32)
            for j in range(lo, hi):
                if y[j] or cand[j] < 0:
                    continue
                gap = abs(int(pos[i]) - int(pos[j]))
                k = np.argmax(best)
                if gap < best[k]:
                    best[k], other[k] = gap, cand[j]
            n = (other >= 0).sum()
            if not n:
                continue
            for t, h in enumerate(recent):
                w = 1.0 / (nclick * np.sqrt(1 + t))
                positives[h, cand[i]] += w
                for c in other:
                    if c >= 0:
                        controls[h, c] += w / n


@njit
def apply_lift(hist, hoff, cand, coff, lift, prior):
    result = np.zeros((len(cand), 3), np.float32)
    for q in range(len(coff) - 1):
        recent = intents(hist[hoff[q] : hoff[q + 1]])
        for i in range(coff[q], coff[q + 1]):
            c = cand[i]
            if c < 0:
                continue
            result[i, 2] = prior[c]
            if not len(recent):
                continue
            denom, avg, strongest = 0.0, 0.0, -10.0
            for t, h in enumerate(recent):
                w = 1.0 / np.sqrt(1 + t)
                val = lift[h, c]
                avg += w * val
                denom += w
                strongest = max(strongest, val)
            result[i, 0], result[i, 1] = avg / denom, strongest
    return result


def batches(folder, columns):
    for path in sorted((folder / "impressions").glob("part-*.parquet")):
        yield from pq.ParquetFile(path).iter_batches(batch_size=2048, columns=columns)


def unpack(batch, codes):
    cand_key, hist_key = FIELDS
    return (
        codes[flatten(batch, hist_key)],
        offsets(batch, hist_key),
        codes[flatten(batch, cand_key)],
        offsets(batch, cand_key),
    )


def run(raw, out):
    torch.set_float32_matmul_precision("high")
    train = raw / "train"
    bank = embedding_bank(train)
    centers = fit_centers(bank)
    codes = quantize(bank, centers)
    positives = np.zeros((N_CENTERS, N_CENTERS), np.float64)
    controls = np.zeros_like(positives)
    rows = 0
    for b in batches(train, [*FIELDS, "target", "pos"]):
        count_choices(
            *unpack(b, codes), flatten(b, "target"), flatten(b, "pos"), positives, controls
        )
        rows += len(b)
    pc, nc = positives.sum(0), controls.sum(0)
    prior = np.log((pc + 30) / (nc + 30))
    # Shrink each local observed/expected ratio toward its candidate's global rate.
    lift = np.log((positives + 20 * np.exp(prior)) / (controls + 20)) - prior[None, :]
    np.savez_compressed(
        out / "semantic_dictionary.npz", centers=centers.cpu().numpy(), lift=lift, prior=prior
    )
    print("Source feeds", rows, "observed cluster pairs", int((positives > 0).sum()), flush=True)
    for split in ("val", "test"):
        folder = raw / split
        codes = quantize(embedding_bank(folder), centers)
        dest = out / (split + "_semantic.parquet")
        count = 0
        with pq.ParquetWriter(
            dest.with_suffix(".partial"),
            pa.schema(
                [
                    ("feed_id", pa.int64()),
                    ("item_id", pa.int64()),
                    ("semantic_mean", pa.float32()),
                    ("semantic_max", pa.float32()),
                    ("semantic_prior", pa.float32()),
                ]
            ),
            compression="zstd",
        ) as writer:
            for b in batches(folder, [*FIELDS, "feed_id", "item_id"]):
                arrays = unpack(b, codes)
                scores = apply_lift(*arrays, lift, prior)
                table = pa.Table.from_arrays(
                    [
                        np.repeat(b.column("feed_id").to_numpy(), np.diff(arrays[-1])),
                        flatten(b, "item_id"),
                        *scores.T,
                    ],
                    schema=writer.schema,
                )
                writer.write_table(table)
                count += len(table)
        dest.with_suffix(".partial").replace(dest)
        print("Semantic scores", split, count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.raw, args.out)
