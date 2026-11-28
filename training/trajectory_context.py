"""Expose conditional next-open scores for earlier user intents from one frozen encoder."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from trajectory import HISTORY, Trajectory, bank, unpack


@torch.inference_mode()
def predict_context(model, split, out):
    vectors = bank(split, "cuda")
    writer = None
    path = out / (split.name + "_context.parquet")
    temp = path.with_suffix(".partial")
    columns = ["feed_id", "item_id", "category_id", "item_id__embedding_idx", *HISTORY]
    try:
        for shard in sorted((split / "impressions").glob("part-*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=128, columns=columns):
                x, _, length = unpack(batch)
                x = torch.from_numpy(x).cuda()
                length = torch.from_numpy(length).cuda()
                n = np.diff(batch.column("item_id").offsets.to_numpy())
                owner = torch.from_numpy(np.repeat(np.arange(len(n)), n)).cuda()
                local = torch.from_numpy(
                    np.arange(n.sum()) - np.repeat(np.r_[0, n.cumsum()[:-1]], n)
                ).cuda()

                def field(k):
                    return (
                        torch.from_numpy(batch.column(k).flatten().to_numpy().copy()).cuda().long()
                    )

                category = field("category_id")
                with torch.autocast("cuda", torch.bfloat16):
                    h = model.encode(x, vectors)
                    q = F.normalize(model.heads[0](h).float(), dim=-1)
                    key = model.keys(field("item_id__embedding_idx"), category, vectors)
                    keys = key.new_zeros(len(n), max(n), key.shape[1])
                    keys[owner, local] = key
                    sims = (keys @ q.transpose(-1, -2)).float()[owner, local]
                t = torch.arange(h.shape[1], device=h.device)
                age = length[owner, None] - 1 - t
                valid = (age >= 0) & (x[owner, :, 0] >= 0)
                # Mix several plausible prior states in probability space. A duplicate
                # event on the same item contributes at most once per consecutive run.
                latest = torch.cat(
                    (
                        x[:, 1:, 4] != x[:, :-1, 4],
                        torch.ones(len(n), 1, device="cuda", dtype=torch.bool),
                    ),
                    1,
                )
                valid &= latest[owner] | (age == 0)
                log_decay = -age.clamp_min(0) * (0.69314718 / 16)
                last = sims.gather(1, (length[owner, None] - 1).clamp_min(0).long()).squeeze(1)
                last = torch.where(length[owner] > 0, last, 0.0)
                output = {
                    "feed_id": np.repeat(batch.column("feed_id").to_numpy(), n),
                    "item_id": batch.column("item_id").flatten().to_numpy(),
                }
                for name, mask in (
                    ("return_intent", valid),
                    (
                        "same_category_intent",
                        valid & (category[:, None] > 0) & (x[owner, :, 1] == category[:, None]),
                    ),
                ):
                    weights = log_decay.masked_fill(~mask, -1e4)
                    score = (
                        torch.logsumexp(weights + 12 * sims, dim=1)
                        - torch.logsumexp(weights, dim=1)
                    ) / 12
                    output[name] = torch.where(mask.any(1), score - last, 0.0).cpu().numpy()
                table = pa.table(output)
                if writer is None:
                    writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    temp.replace(path)
    print("Scored past intents", split.name, pq.ParquetFile(path).metadata.num_rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with torch.device("cuda"):
        model = Trajectory()
    model.load_state_dict(
        torch.load(args.out / "next_action.pt", map_location="cuda", weights_only=True)["model"]
    )
    model.eval()
    for section in ("val", "test"):
        predict_context(model, args.raw / section, args.out)
