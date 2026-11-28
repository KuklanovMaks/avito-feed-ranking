"""Read train rows in host RAM and look up item vectors on the GPU."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from avito_ranker.data import loader
from avito_ranker.data.flatten import read_feeds, read_flat, read_item_embeddings
from avito_ranker.features.store import load_input
from avito_ranker.model.batch import Batch, unit_length
from avito_ranker.model.config import MAX_HISTORY, load_recipe
from avito_ranker.paths import path


def matrix(file, columns, shape, dtype):
    """Store scaled, interleaved columns for a single random gather per batch."""
    if not file.is_file():
        file.parent.mkdir(exist_ok=True, parents=True)
        pending = file.with_suffix(".partial")
        out = np.lib.format.open_memmap(pending, mode="w+", shape=shape, dtype=dtype)
        for first in range(0, shape[0], 262144):
            rows = slice(first, first + 262144)
            for j, (source, scale) in enumerate(columns):
                values = source[rows]
                out[rows, j] = scale(values) if scale is not None else values
        out.flush()
        del out
        pending.replace(file)
    value = np.load(file, mmap_mode="r")
    if value.shape != shape or value.dtype != np.dtype(dtype):
        raise ValueError(f"Incorrect matrix in {file}")
    return value


class HostSplit(loader.SplitTensors):
    def __init__(self, name, view, device, max_history=MAX_HISTORY):
        self.name = name
        self.view = load_recipe(view).view if isinstance(view, str) else view
        self.device = torch.device(device)
        self.max_history = max_history
        meta = read_feeds(name)

        def column(key):
            return meta[key].to_numpy().astype(np.int64)

        self.feed_sizes = column("M")
        self.history_lengths = column("H")
        self.candidate_offsets = column("cand_off")
        self.history_offsets = column("hist_off")
        self.user_ids = column("user_id")
        self.user_embedding = read_flat(name, "user_emb")
        self.candidate_embedding_row = read_flat(name, "cand_emb_idx")
        self.candidate_category = read_flat(name, "cand_category_id")
        self.history_embedding_row = read_flat(name, "hist_emb_idx")
        self.targets = read_flat(name, "cand_target") if name != "test" else None
        self.candidate_position = read_flat(name, "cand_pos") if name == "train" else None
        self.domain_mix = self.finetune_extras = None
        # Prefer RAM to swapped random pages; approximately 10 GiB stay on board.
        self.item_table = torch.from_numpy(read_item_embeddings(name)).to(self.device)
        store = path("data.flat") / name / "host_batches"
        fingerprint = hashlib.sha256(
            json.dumps(self.view.to_rows(), sort_keys=True).encode()
        ).hexdigest()[:16]
        self.inputs = matrix(
            store / f"inputs_{fingerprint}.npy",
            [(load_input(name, c.file, mmap=True), c.scale) for c in self.view.columns],
            (self.n_candidates, self.view.n_inputs),
            np.float16,
        )
        self.candidate_numeric = matrix(
            store / "numeric.npy",
            [(read_flat(name, f"cand_f{k}"), None) for k in range(1, 6)],
            (self.n_candidates, 5),
            np.float32,
        )
        self.history_fields = matrix(
            store / "history_fields.npy",
            [
                (read_flat(name, "hist_" + k), None)
                for k in ["category_id", "event_type", "event_source"]
            ],
            (self.n_history, 3),
            np.uint8,
        )

    @torch.no_grad()
    def gather(self, feed_ids, with_positions=False):
        ids = np.asarray(feed_ids, dtype=np.int64)

        def send(value):
            return torch.from_numpy(np.ascontiguousarray(value)).to(self.device)

        size = self.feed_sizes[ids]
        history = np.minimum(self.max_history, self.history_lengths[ids])
        width = int(np.ceil(size.max() / loader.SIZE_STEP)) * loader.SIZE_STEP
        depth = min(
            self.max_history,
            max(1, int(np.ceil(history.max() / loader.HISTORY_STEP))) * loader.HISTORY_STEP,
        )
        slot = np.arange(width)[None, :]
        hslot = np.arange(depth)[None, :]
        valid = slot < size[:, None]
        hvalid = hslot < history[:, None]
        row = self.candidate_offsets[ids, None] + np.where(valid, slot, 0)
        event = np.minimum(
            self.history_offsets[ids, None] + np.where(hvalid, hslot, 0), self.n_history - 1
        )
        ci = send(self.candidate_embedding_row[row]).long()
        hi = send(self.history_embedding_row[event]).long()
        cmask, hmask = send(valid), send(hvalid)
        missing, hmissing = ci < 0, (hi < 0) | ~hmask
        embed = self.item_table[ci.clamp_min(0)].float().masked_fill_(missing.unsqueeze(-1), 0.0)
        memory = self.item_table[hi.clamp_min(0)].float().masked_fill_(hmissing.unsqueeze(-1), 0.0)
        users = send(self.user_embedding[ids]).float()
        fields = send(self.history_fields[event]).long()
        idx = send(ids)
        return Batch(
            feed_index=idx,
            feed_size=send(size),
            history_length=send(history),
            is_anonymous=send(self.user_ids[ids] == 0),
            candidate_mask=cmask,
            candidate_row=send(row),
            candidate_embedding=embed,
            candidate_unit=unit_length(embed),
            candidate_no_embedding=missing,
            candidate_category=send(self.candidate_category[row]).long(),
            candidate_numeric=send(self.candidate_numeric[row]),
            history_mask=hmask,
            history_unit=unit_length(memory),
            history_has_embedding=~hmissing,
            history_category=fields[:, :, 0],
            history_event_type=fields[:, :, 1],
            history_event_source=fields[:, :, 2],
            user_embedding=users,
            user_unit=unit_length(users),
            inputs=send(self.inputs[row]).float(),
            target=None if self.targets is None else send(self.targets[row]).float() * cmask,
            position=send(self.candidate_position[row]).long()
            if with_positions and self.candidate_position is not None
            else None,
            domain_mix=None if self.domain_mix is None else self.domain_mix[idx],
        )


def load_split(name, view, device, max_history=MAX_HISTORY):
    if name == "train":
        return HostSplit(name, view, device, max_history)
    return loader.load_split(name, view, device, max_history)
