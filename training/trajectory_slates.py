"""Supervised slate ranker initialized from the next-action encoder."""

import argparse
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import nn
from torch.nn import functional as F

from trajectory import HISTORY, Trajectory, bank, unpack


FIELDS = [f"f{k}" for k in range(1, 6)]
COLUMNS = ["user_embedding", "category_id", "item_id__embedding_idx", *FIELDS, *HISTORY]


def pack(batch, training):
    hist, _, length = unpack(batch)
    cat = batch.column("category_id")
    off = cat.offsets.to_numpy()
    size = np.diff(off)
    idx = np.arange(size.max())[None, :] + (off[:-1] - off[0])[:, None]
    mask = np.arange(size.max())[None, :] < size[:, None]

    def padded(k, fill=0):
        v = batch.column(k).flatten().to_numpy()
        return np.where(mask, v[idx.clip(0, len(v) - 1)], fill)

    arrays = dict(
        hist=hist,
        length=length,
        user=batch.column("user_embedding").flatten().to_numpy().reshape(-1, 128),
        idx=padded("item_id__embedding_idx", -1),
        cat=padded("category_id"),
        f=np.stack([padded(k) for k in FIELDS], -1).astype(np.float16),
        size=size,
    )
    if training:
        arrays.update(y=padded("target"), pos=padded("pos"))
    return arrays


def sample_train(raw, limit):
    paths = sorted((raw / "impressions").glob("part-*.parquet"))
    count = sum(pq.ParquetFile(f).metadata.num_rows for f in paths)
    rng = np.random.default_rng(2611)
    storage = None
    m = 0
    for path in rng.permutation(paths):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=2048, columns=[*COLUMNS, "target", "pos"]
        ):
            keep = np.flatnonzero(rng.random(len(batch)) < min(1.0, limit / count))[: limit - m]
            if not len(keep):
                continue
            data = pack(batch.take(pa.array(keep)), True)
            if storage is None:
                storage = {}
                for k, v in data.items():
                    dims = v.shape[1:]
                    if k in ("f", "idx", "cat", "y", "pos"):
                        dims = (301, *dims[1:])
                    storage[k] = np.zeros((limit, *dims), dtype=v.dtype)
            for k, v in data.items():
                target = storage[k][m : m + len(keep)]
                if k in ("f", "idx", "cat", "y", "pos"):
                    target[:, : v.shape[1]] = v
                else:
                    target[:] = v
            m += len(keep)
        if m == limit:
            break
    print("Supervised train feeds", m, flush=True)
    return {k: v[:m] for k, v in storage.items()}


class SlateModel(nn.Module):
    def __init__(self, trajectory):
        super().__init__()
        self.traj = trajectory
        self.item = nn.Linear(128, 32)
        self.user = nn.Linear(128, 32)
        self.memory = nn.Linear(128, 32)
        self.content = nn.Linear(128, 32)
        self.head = nn.Sequential(
            nn.Linear(32 * 5 + 24, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(160, 96),
            nn.SiLU(),
        )
        self.local = nn.Linear(96, 48)
        self.context = nn.Linear(96, 48)
        self.score = nn.Sequential(nn.Linear(96 + 48, 64), nn.SiLU(), nn.Linear(64, 1))
        self.production = nn.Linear(96, 1)
        self.exam = nn.Parameter(torch.zeros(8))

    def forward(self, b, v):
        h = b["hist"]
        idx, cat = b["idx"].long(), b["cat"].long()
        sizes = b["size"].long()
        valid = torch.arange(idx.shape[1], device=idx.device) < sizes[:, None]
        age = b["length"][:, None] - 1 - torch.arange(h.shape[1], device=idx.device)
        hv = age >= 0
        history = self.traj.encode(h, v)
        latest = history[
            torch.arange(len(h), device=h.device), (b["length"] - 1).long().clamp_min(0)
        ]
        item = self.traj.token(idx, cat, v)
        key = F.normalize(self.traj.key(item).float(), dim=-1)
        signal = [
            (key * F.normalize(a(latest).float(), dim=-1)[:, None]).sum(-1) for a in self.traj.heads
        ]
        raw = F.normalize(v[idx.clamp_min(0)].float(), dim=-1) * (idx >= 0).unsqueeze(-1)
        past = F.normalize(v[h[:, :, 0].long().clamp_min(0)].float(), dim=-1)
        sim = raw @ past.transpose(1, 2)
        ok = hv & (h[:, :, 0] >= 0)
        near = (sim.masked_fill(~ok[:, None], -2)).topk(8, dim=-1)
        soft = F.softmax(8 * near.values.float(), dim=-1) * (near.values > -2)
        retrieved = self.memory(history)
        own = torch.arange(len(h), device=h.device)[:, None, None]
        attended = (retrieved[own, near.indices] * soft[:, :, :, None]).sum(2)
        user = F.normalize(b["user"].float(), dim=-1)
        cos = (raw * user[:, None]).sum(-1)
        same = (cat[:, :, None] == h[:, None, :, 1]) & (cat[:, :, None] > 0) & hv[:, None]
        f = b["f"].float().nan_to_num().clamp(-20, 20)
        mean = (f * valid[:, :, None]).sum(1, keepdim=True) / sizes[:, None, None]
        std = (
            ((f - mean).square() * valid[:, :, None]).sum(1, keepdim=True) / sizes[:, None, None]
        ).sqrt()
        # Midranks for ties preserve candidate permutation equivariance.
        fs = f.transpose(1, 2).contiguous()
        sorted_f = fs.masked_fill(~valid[:, None], float("inf")).sort(dim=-1).values
        rank = (
            torch.searchsorted(sorted_f, fs) + torch.searchsorted(sorted_f, fs, right=True)
        ).float() * 0.5
        rank = rank.transpose(1, 2) / sizes[:, None, None]
        scalars = [
            cos,
            near.values[:, :, 0].clamp_min(-1),
            soft.sum(2),
            same.float().sum(-1) / b["length"][:, None].clamp_min(1),
            (sim.masked_fill(~(same & ok[:, None]), -2).amax(-1)).clamp_min(-1),
            *signal,
            sizes.float().log()[:, None].expand_as(cos) / 5,
            b["length"].float().log1p()[:, None].expand_as(cos) / 5,
        ]
        uf = self.user(user * math.sqrt(128))[:, None].expand(-1, idx.shape[1], -1)
        cf = self.content(raw * math.sqrt(128))
        last = self.memory(latest)[:, None].expand_as(cf)
        inputs = torch.cat(
            (
                self.item(item),
                uf * cf,
                cf,
                attended,
                last,
                f,
                ((f - mean) / std.clamp_min(0.01)).clamp(-5, 5),
                rank,
                torch.stack(scalars, -1),
            ),
            dim=-1,
        )
        z = self.head(inputs)
        ctx = self.context((z * valid[:, :, None]).sum(1) / sizes[:, None])[:, None]
        return (
            self.score(torch.cat([z, self.local(z) * ctx], -1)).squeeze(-1).float(),
            self.production(z).squeeze(-1).float(),
            valid,
        )


def tensorbatch(data, ix, device):
    width = int(data["size"][ix].max())
    b = {}
    for k, v in data.items():
        piece = v[ix]
        if k in ("f", "idx", "cat", "y", "pos"):
            piece = piece[:, :width]
        b[k] = torch.from_numpy(np.ascontiguousarray(piece)).to(device)
    return b


def train(raw, out, limit, epochs):
    torch.manual_seed(2611)
    torch.set_float32_matmul_precision("high")
    traj = Trajectory()
    traj.load_state_dict(
        torch.load(out / "next_action.pt", map_location="cpu", weights_only=True)["model"]
    )
    model = SlateModel(traj).cuda()
    v = bank(raw / "train", "cuda")
    data = sample_train(raw / "train", limit)
    trunk = list(model.traj.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("traj.")]
    opt = torch.optim.AdamW(
        [{"params": trunk, "lr": 0.00006}, {"params": other, "lr": 0.00060}], weight_decay=0.025
    )
    sizes = data["size"]
    steps = math.ceil(len(sizes) / 96)
    seed = 2611
    ck = out / "trajectory_slate.pt"
    start = 0
    if ck.exists():
        state = torch.load(ck, map_location="cuda", weights_only=True)
        if (limit, epochs) != (state["limit"], state["epochs"]):
            raise ValueError("Incompatible supervised checkpoint")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start = state["epoch"]
    for epoch in range(start, epochs):
        model.train()
        torch.manual_seed(seed + epoch)
        rng = np.random.default_rng(seed + epoch)
        shuffled = rng.permutation(len(sizes))
        # Sort locally, then shuffle complete batches to keep full feeds and little padding.
        batches = []
        for start_ix in range(0, len(shuffled), 3072):
            chunk = shuffled[start_ix : start_ix + 3072]
            chunk = chunk[np.argsort(sizes[chunk], kind="stable")]
            batches.extend(chunk[i : i + 96] for i in range(0, len(chunk), 96))
        for j, i in enumerate(rng.permutation(len(batches))):
            ix = batches[i]
            b = tensorbatch(data, ix, "cuda")
            step = epoch * steps + j
            rate = min(1.0, (step + 1) / 220) * (
                0.15 + 0.85 * (1 + math.cos(math.pi * step / (steps * epochs))) / 2
            )
            for g, lr in zip(opt.param_groups, (0.00006, 0.00060)):
                g["lr"] = lr * rate
            with torch.autocast("cuda", torch.bfloat16):
                logits, production, valid = model(b, v)
                pos = b["pos"].float()
                bucket = torch.bucketize(
                    pos, torch.tensor([1, 3, 7, 15, 31, 63, 127], device=v.device, dtype=pos.dtype)
                )
                clicks = F.log_softmax(
                    (logits + model.exam[bucket]).masked_fill(~valid, -1e4), dim=1
                )
                y = b["y"].float() * valid
                choice = -(clicks * y).sum(1) / y.sum(1).clamp_min(1)
                prior = F.softmax((-pos / 10).masked_fill(~valid, -1e4), dim=1)
                plog = F.log_softmax(production.masked_fill(~valid, -1e4), dim=1)
                loss = (choice - 0.18 * (prior * plog).sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            opt.step()
            if step % 500 == 0:
                print(
                    "slate update",
                    step,
                    "of",
                    steps * epochs,
                    "loss",
                    float(loss.detach()),
                    flush=True,
                )
        tmp = ck.with_suffix(".tmp")
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch + 1,
                epochs=epochs,
                limit=limit,
            ),
            tmp,
        )
        tmp.replace(ck)
        print("Saved slate epoch", epoch + 1, flush=True)
    return model.eval()


@torch.inference_mode()
def predict(model, folder, out):
    v = bank(folder, "cuda")
    dest = out / (folder.name + "_supervised.parquet")
    writer = None
    try:
        for f in sorted((folder / "impressions").glob("part-*.parquet")):
            for batch in pq.ParquetFile(f).iter_batches(
                batch_size=96, columns=["feed_id", "item_id", *COLUMNS]
            ):
                data = pack(batch, False)
                b = tensorbatch(data, np.arange(len(batch)), "cuda")
                with torch.autocast("cuda", torch.bfloat16):
                    click, production, valid = model(b, v)
                result = pa.table(
                    {
                        "feed_id": np.repeat(batch.column("feed_id").to_numpy(), data["size"]),
                        "item_id": batch.column("item_id").flatten().to_numpy(),
                        "supervised": click[valid].cpu().numpy(),
                        "production": production[valid].cpu().numpy(),
                    }
                )
                if writer is None:
                    writer = pq.ParquetWriter(
                        dest.with_suffix(".partial"), result.schema, compression="zstd"
                    )
                writer.write_table(result)
    finally:
        if writer is not None:
            writer.close()
    dest.with_suffix(".partial").replace(dest)
    print("Supervised scores", folder.name, pq.ParquetFile(dest).metadata.num_rows, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--feeds", type=int, default=550000)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    net = train(args.raw, args.out, args.feeds, args.epochs)
    torch.cuda.empty_cache()
    for split in ("val", "test"):
        predict(net, args.raw / split, args.out)
