"""Read-only ragged datasets and padding confined to one physical batch."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from .schema import ARRAY_LAYOUT, SCHEMA_VERSION


@dataclass(frozen=True)
class FeedIndex:
    index: int
    group: int = 0
    group_size: int = 1
    group_end: bool = True


class FeedDataset(Dataset):
    """Multiple splits retain distinct embedding address spaces, including in refit."""

    def __init__(self, cache_dirs):
        self.paths = [Path(path) for path in cache_dirs]
        self.manifests = [json.loads((p / "manifest.json").read_text()) for p in self.paths]
        if any(m["schema"] != SCHEMA_VERSION for m in self.manifests):
            raise ValueError("The cache uses a different feature schema.")
        self._validate_storage()
        self.ends = np.cumsum([m["feeds"] for m in self.manifests])
        self._arrays = None
        self._pid = None
        self.candidate_lengths = self._lengths("candidate_offsets")
        self.history_lengths = self._lengths("history_offsets")
        positives = np.concatenate(
            [np.fromfile(p / "positives.bin", dtype=np.int32) for p in self.paths]
        )
        self.eligible = np.flatnonzero((positives > 0) & (positives < self.candidate_lengths))

    def _lengths(self, name):
        lengths = []
        for path, manifest in zip(self.paths, self.manifests):
            offsets = np.fromfile(path / f"{name}.bin", dtype=np.int64)
            total = manifest["candidates" if name.startswith("candidate") else "histories"]
            difference = np.diff(offsets)
            if offsets[0] != 0 or offsets[-1] != total or (difference < 0).any():
                raise ValueError(f"Invalid ragged offsets in {path / name}")
            if name.startswith("candidate") and (difference == 0).any():
                raise ValueError("Candidate feeds must be nonempty.")
            if name.startswith("history") and (difference > 256).any():
                raise ValueError("Cached history exceeds 256 events.")
            lengths.append(difference)
        return np.concatenate(lengths)

    def _validate_storage(self):
        for path, manifest in zip(self.paths, self.manifests):
            for name, (dtype, trailing) in ARRAY_LAYOUT.items():
                if name.endswith("offsets"):
                    rows = manifest["feeds"] + 1
                elif name.startswith("candidate_") or name in ("item_id", "target"):
                    rows = manifest["candidates"]
                elif name.startswith("history_"):
                    rows = manifest["histories"]
                else:
                    rows = manifest["feeds"]
                expected = rows * int(np.prod(trailing)) * np.dtype(dtype).itemsize
                if (path / f"{name}.bin").stat().st_size != expected:
                    raise ValueError(f"Incomplete or inconsistent cache file: {path / name}")

    def _open(self):
        if self._pid == os.getpid():
            return
        self._arrays = []
        for path in self.paths:
            arrays = {}
            for name, (dtype, trailing) in ARRAY_LAYOUT.items():
                filename = path / f"{name}.bin"
                if filename.stat().st_size:
                    arrays[name] = np.memmap(filename, dtype=dtype, mode="r").reshape(
                        (-1, *trailing)
                    )
                else:
                    arrays[name] = np.empty((0, *trailing), dtype=dtype)
            self._arrays.append(arrays)
        self._pid = os.getpid()

    def __getstate__(self):
        return {**self.__dict__, "_arrays": None, "_pid": None}

    def __len__(self):
        return int(self.ends[-1])

    def __getitem__(self, reference):
        self._open()
        reference = reference if isinstance(reference, FeedIndex) else FeedIndex(int(reference))
        split = int(np.searchsorted(self.ends, reference.index, side="right"))
        index = reference.index - (int(self.ends[split - 1]) if split else 0)
        arrays = self._arrays[split]
        cs = slice(*arrays["candidate_offsets"][index : index + 2])
        hs = slice(*arrays["history_offsets"][index : index + 2])
        result = {"split": split, "reference": reference}
        for name in ARRAY_LAYOUT:
            if name.endswith("offsets"):
                continue
            is_candidate = name.startswith("candidate_") or name in (
                "item_id",
                "target",
            )
            selection = cs if is_candidate else hs if name.startswith("history_") else index
            result[name] = arrays[name][selection]
        return result


def collate_feeds(rows):
    """All candidates are retained; H=0 receives a masked storage slot only."""
    m = max(len(row["item_id"]) for row in rows)
    h = max(1, max(len(row["history_index"]) for row in rows))
    result = {}
    candidate_names = {name for name in rows[0] if name.startswith("candidate_")} | {
        "item_id",
        "target",
    }
    for name, value in rows[0].items():
        if name == "reference":
            continue
        if name in candidate_names or name.startswith("history_"):
            size = m if name in candidate_names else h
            trailing = np.asarray(value).shape[1:]
            fill = -1 if name.endswith("index") or name == "target" else 0
            array = np.full((len(rows), size, *trailing), fill, dtype=np.asarray(value).dtype)
            for i, row in enumerate(rows):
                array[i, : len(row[name])] = row[name]
        else:
            array = np.stack([row[name] for row in rows])
        result[name] = torch.from_numpy(array)
    result["candidate_mask"] = (
        torch.arange(m)[None] < torch.tensor([len(r["item_id"]) for r in rows])[:, None]
    )
    result["history_mask"] = (
        torch.arange(h)[None] < torch.tensor([len(r["history_index"]) for r in rows])[:, None]
    )
    ref = rows[-1]["reference"]
    result["group"] = ref.group
    result["group_size"] = ref.group_size
    result["group_end"] = ref.group_end
    return result


def make_loader(dataset, sampler, workers=4, prefetch_factor=2, seed=42):
    options = dict(
        dataset=dataset,
        batch_sampler=sampler,
        collate_fn=collate_feeds,
        num_workers=workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(seed),
    )
    if workers:
        options.update(
            persistent_workers=True,
            prefetch_factor=prefetch_factor,
            multiprocessing_context="spawn",
        )
    return DataLoader(**options)


def feed_progress(loader, description, position=0, leave=True):
    """Report consumed feeds; dynamic microbatch counts need not be precomputed."""
    with tqdm(
        total=len(loader.batch_sampler.indices),
        desc=description,
        unit="feed",
        position=position,
        leave=leave,
        dynamic_ncols=True,
        mininterval=1.0,
    ) as progress:
        for batch in loader:
            yield batch
            progress.update(len(batch["feed_id"]))
