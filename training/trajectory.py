"""Train a content-based next-action encoder on pre-validation histories."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from numba import njit
from torch import nn
from torch.nn import functional as F


LENGTH = 128
FIELDS = ("item_id__embedding_idx", "category_id", "event_type", "event_source", "item_id")
HISTORY = ["history__" + k for k in FIELDS]


@njit
def pack_history(offset, index, category, event, source, item):
    n = len(offset) - 1
    x = np.zeros((n, LENGTH, 5), np.int32)
    x[:, :, 0] = -1
    # Columns signify next new feed open and next new item, respectively.
    targets = np.full((n, LENGTH, 2), -1, np.int16)
    sizes = np.minimum(np.diff(offset), LENGTH).astype(np.int32)
    for b in range(n):
        begin, end = offset[b], offset[b + 1]
        seen = set()
        fresh = np.zeros(sizes[b], np.bool_)
        for j in range(end - 1, begin - 1, -1):
            key = item[j]
            first = key > 0 and key not in seen
            seen.add(key)
            t = sizes[b] - 1 - (j - begin)
            if t >= 0:
                fresh[t] = first and index[j] >= 0
                x[b, t, 0], x[b, t, 1], x[b, t, 2], x[b, t, 3], x[b, t, 4] = (
                    index[j],
                    category[j],
                    event[j],
                    source[j],
                    key,
                )
        next_open, next_any = -1, -1
        for t in range(sizes[b] - 1, -1, -1):
            targets[b, t, 0], targets[b, t, 1] = next_open, next_any
            if fresh[t]:
                next_any = t
                if x[b, t, 2] == 1 and x[b, t, 3] == 1:
                    next_open = t
    return x, targets, sizes


def unpack(batch):
    cols = [batch.column(k) for k in HISTORY]
    off = cols[0].offsets.to_numpy()
    return pack_history(off - off[0], *(c.flatten().to_numpy() for c in cols))


def bank(folder, device):
    path = folder / "item_embeddings"
    meta = json.loads((path / "data.meta").read_text())
    data = np.memmap(
        path / "data.memmap", mode="c", dtype=meta["dtype"], shape=tuple(meta["shape"])
    )
    return torch.from_numpy(data).to(device)


def histories(folder, limit, device):
    shards = sorted((folder / "impressions").glob("part-*.parquet"))
    rng = np.random.default_rng(1126)
    # Sample from every train shard; exclude repeated snapshots of logged-in users.
    count = sum(pq.ParquetFile(f).metadata.num_rows for f in shards)
    ratio = min(1.0, 1.30 * limit / count)
    seen = set()
    x_all, y_all, length_all = [], [], []
    total = 0
    for path in rng.permutation(shards):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=2048, columns=["user_id", *HISTORY]
        ):
            users = batch.column("user_id").to_numpy()
            sampled = np.flatnonzero(rng.random(len(users)) < ratio)
            keep = []
            for i in sampled:
                u = int(users[i])
                if u and u in seen:
                    continue
                if u:
                    seen.add(u)
                keep.append(i)
            if not keep:
                continue
            x, y, length = unpack(batch.take(pa.array(keep)))
            ok = (y[:, :, 0] >= 0).any(1) | (y[:, :, 1] >= 0).any(1)
            x_all.append(x[ok])
            y_all.append(y[ok])
            length_all.append(length[ok])
            total += ok.sum()
        if total >= limit:
            break
    print("Train sequences", int(min(total, limit)), flush=True)
    return [
        torch.from_numpy(np.concatenate(a)[:limit]).to(device) for a in (x_all, y_all, length_all)
    ]


class Trajectory(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.content = nn.Sequential(nn.Linear(128, width), nn.LayerNorm(width))
        self.category = nn.Embedding(128, width)
        self.event = nn.Embedding(32, width)
        self.source = nn.Embedding(64, width)
        self.position = nn.Embedding(LENGTH, width)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    width,
                    4,
                    3 * width,
                    dropout=0.08,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                )
                for _ in range(3)
            ]
        )
        self.final = nn.LayerNorm(width)
        self.heads = nn.ModuleList([nn.Linear(width, 96) for _ in range(2)])
        self.key = nn.Linear(width, 96)
        self.register_buffer("mask", torch.ones(LENGTH, LENGTH, dtype=torch.bool).triu(1))

    def token(self, index, cat, vectors):
        v = F.normalize(vectors[index.long().clamp_min(0)].float(), dim=-1)
        return self.content(v * (index >= 0).unsqueeze(-1) * math.sqrt(128)) + self.category(
            cat.long()
        )

    def encode(self, x, vectors):
        h = self.token(x[:, :, 0], x[:, :, 1], vectors)
        h = h + self.event(x[:, :, 2].long()) + self.source(x[:, :, 3].long())
        h = h + self.position(torch.arange(x.shape[1], device=x.device))
        for layer in self.layers:
            h = layer(h, src_mask=self.mask[: x.shape[1], : x.shape[1]], is_causal=True)
        return self.final(h)

    def keys(self, idx, cat, vectors):
        return F.normalize(self.key(self.token(idx, cat, vectors)).float(), dim=-1)


def train_model(raw, out, limit, epochs):
    torch.manual_seed(1126)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    vectors = bank(raw / "train", device)
    x, targets, length = histories(raw / "train", limit, device)
    model = Trajectory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00065, weight_decay=0.03)
    batches = math.ceil(len(x) / 192)
    updates = epochs * batches
    start = 0
    checkpoint = out / "next_action.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if (state["limit"], state["epochs"], state["sequences"]) != (limit, epochs, len(x)):
            raise ValueError("Checkpoint configuration differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start = state["epoch"]
    for epoch in range(start, epochs):
        torch.manual_seed(1126 + epoch)
        model.train()
        for i, rows in enumerate(torch.randperm(len(x), device=device).split(192)):
            step = epoch * batches + i
            warm = min(150, max(1, updates // 10))
            scale = min(1.0, (step + 1) / warm) * (
                0.12
                + 0.88 * (1 + math.cos(math.pi * max(0, step - warm) / max(1, updates - warm))) / 2
            )
            optimizer.param_groups[0]["lr"] = 0.00065 * scale
            batch, future = x[rows], targets[rows]
            with torch.autocast("cuda", torch.bfloat16):
                hidden = model.encode(batch, vectors)
                loss = hidden.sum() * 0
                for head, weight in enumerate((1.0, 0.35)):
                    b, t = torch.where(future[:, :, head] >= 0)
                    if len(b) < 2:
                        continue
                    take = torch.randperm(len(b), device=device)[:768]
                    b, t = b[take], t[take]
                    nxt = batch[b, future[b, t, head].long()]
                    query = F.normalize(model.heads[head](hidden[b, t]).float(), dim=-1)
                    keys = model.keys(nxt[:, 0], nxt[:, 1], vectors)
                    logits = 12 * (query @ keys.T).float()
                    duplicate = nxt[:, 4, None] == nxt[None, :, 4]
                    duplicate.fill_diagonal_(False)
                    logits = logits.masked_fill(duplicate, -1e4)
                    loss = loss + weight * F.cross_entropy(
                        logits, torch.arange(len(b), device=device)
                    )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
            if step % 250 == 0:
                print("update", step, "of", updates, "loss", float(loss.detach()), flush=True)
        temp = checkpoint.with_suffix(".tmp")
        torch.save(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epochs": epochs,
                "limit": limit,
                "sequences": len(x),
            },
            temp,
        )
        temp.replace(checkpoint)
        print("Saved epoch", epoch + 1, flush=True)
    return model


@torch.inference_mode()
def predict(model, folder, out):
    vectors = bank(folder, "cuda")
    model.eval()
    columns = ["feed_id", "item_id", "item_id__embedding_idx", "category_id", *HISTORY]
    writer = None
    dest = out / (folder.name + "_trajectory.parquet")
    temp = dest.with_suffix(".partial")
    try:
        for path in sorted((folder / "impressions").glob("part-*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=192, columns=columns):
                x, _, length = unpack(batch)
                x = torch.from_numpy(x).cuda()
                ids = torch.arange(len(x), device="cuda")
                last = torch.from_numpy(np.maximum(length - 1, 0)).cuda().long()
                n = np.diff(batch.column("item_id").offsets.to_numpy())
                own = torch.from_numpy(np.repeat(np.arange(len(n)), n)).cuda()

                def tensor(k):
                    return torch.from_numpy(batch.column(k).flatten().to_numpy().copy()).cuda()

                ci = tensor("item_id__embedding_idx")
                with torch.autocast("cuda", torch.bfloat16):
                    keys = model.keys(ci, tensor("category_id"), vectors)
                    h = model.encode(x, vectors)[ids, last]
                    output = {
                        "feed_id": np.repeat(batch.column("feed_id").to_numpy(), n),
                        "item_id": batch.column("item_id").flatten().to_numpy(),
                    }
                    for i, name in enumerate(("next_open", "next_any")):
                        query = F.normalize(model.heads[i](h).float(), dim=-1)
                        s = (query[own] * keys).sum(-1)
                        valid = torch.from_numpy(length).cuda()[own] > 0
                        output[name] = torch.where(valid, s, 0.0).cpu().numpy()
                table = pa.table(output)
                if writer is None:
                    writer = pq.ParquetWriter(temp, table.schema, compression="zstd")
                writer.write_table(table)
    finally:
        if writer is not None:
            writer.close()
    temp.replace(dest)
    print("Scored", folder.name, pq.ParquetFile(dest).metadata.num_rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequences", type=int, default=360000)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fitted = train_model(args.raw, args.out, args.sequences, args.epochs)
    torch.cuda.empty_cache()
    for part in ("val", "test"):
        predict(fitted, args.raw / part, args.out)
