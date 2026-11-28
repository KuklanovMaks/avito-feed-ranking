"""Position- and slate-size-adjusted item priors from strictly earlier train impressions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numba import njit


def batches(folder, cols):
    for f in sorted((folder / "impressions").glob("part-*.parquet")):
        yield from pq.ParquetFile(f).iter_batches(batch_size=2048, columns=cols)


def array(b, k):
    return b.column(k).flatten().to_numpy(zero_copy_only=False)


def offsets(b, k):
    o = b.column(k).offsets.to_numpy()
    return o - o[0]


@njit
def scan(ts, off, item, y, pos, cut, ctr, nobs, imps, clicks, expected, recent, stage):
    for q, t in enumerate(ts):
        if t >= cut:
            continue
        a, b = off[q], off[q + 1]
        k = min(7, int(np.log2(max(b - a, 1))))
        for i in range(a, b):
            p = min(127, max(0, int(pos[i])))
            if stage == 1:
                ctr[k, p] += y[i]
                nobs[k, p] += 1
                continue
            key = item[i]
            if key <= 0 or key >= len(imps):
                continue
            imps[key] += 1
            clicks[key] += y[i]
            expected[key] += ctr[k, p]
            recent[key] += int(t >= cut - 3 * 86400)


def run(raw, out):
    latest_id, cut = 0, 2**62
    for split in ("val", "test"):
        for b in batches(raw / split, ["timestamp", "item_id"]):
            latest_id = max(latest_id, int(array(b, "item_id").max()))
            cut = min(cut, int(b.column("timestamp").to_numpy().min()))
    n = latest_id + 1
    imps = np.zeros(n, np.int32)
    clicks = np.zeros(n, np.int32)
    expected = np.zeros(n, np.float32)
    recent = np.zeros(n, np.int32)
    ctr, nobs = np.zeros((8, 128)), np.zeros((8, 128))
    total = 0
    for stage in (1, 2):
        for b in batches(raw / "train", ["item_id", "timestamp", "target", "pos"]):
            t = b.column("timestamp").to_numpy()
            if stage == 1:
                total += int((t < cut).sum())
            scan(
                t,
                offsets(b, "item_id"),
                array(b, "item_id"),
                array(b, "target"),
                array(b, "pos"),
                cut,
                ctr,
                nobs,
                imps,
                clicks,
                expected,
                recent,
                stage,
            )
        if stage == 1:
            ctr = (ctr + 20 * ctr.sum() / nobs.sum()) / (nobs + 20)
    rate = recent.sum(dtype=np.int64) / max(1, imps.sum(dtype=np.int64))
    (out / "exposure_source.json").write_text(
        json.dumps(
            dict(
                feeds=total,
                cutoff=cut,
                last_three_days_exposure_share=rate,
                position_size_rates=ctr.tolist(),
            )
        )
    )
    for split in ("val", "test"):
        path = out / (split + "_exposure.parquet")
        schema = pa.schema(
            [
                ("feed_id", pa.int64()),
                ("item_id", pa.int64()),
                ("prior_views", pa.int32()),
                ("position_lift", pa.float32()),
                ("exposure_trend", pa.float32()),
            ]
        )
        cold, rows = 0, 0
        with pq.ParquetWriter(path.with_suffix(".partial"), schema, compression="zstd") as writer:
            for b in batches(raw / split, ["feed_id", "item_id"]):
                ids = array(b, "item_id")
                views = imps[ids]
                lift = np.log((clicks[ids] + 3) / (expected[ids] + 3))
                trend = np.log((recent[ids] + 8 * rate + 1e-5) / ((views + 8) * rate + 1e-5))
                owner = np.repeat(b.column("feed_id").to_numpy(), np.diff(offsets(b, "item_id")))
                writer.write_table(
                    pa.Table.from_arrays(
                        [owner, ids, views, lift.astype("float32"), trend.astype("float32")],
                        schema=schema,
                    )
                )
                cold += (views == 0).sum()
                rows += len(views)
        path.with_suffix(".partial").replace(path)
        print("Exposure scores", split, rows, "cold", cold, "train feeds", total, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.raw, a.out)
