"""Training-only sidecar slices, with unchanged feed sampling and candidate order."""

import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from avito_ranker.data import FeedIndex, collate_feeds


class PositionDataset(Dataset):
    def __init__(self, original, sidecar):
        if len(original.paths) != 1 or original.manifests[0]["split"] != "train":
            raise ValueError(
                "Position sidecar supports only the original single train split."
            )
        self.original, self.sidecar = original, Path(sidecar)
        self._pid = self._positions = self._offsets = None

    def __getattr__(self, name):
        if name.startswith("_") or name == "original":
            raise AttributeError(name)
        return getattr(self.original, name)

    def __getstate__(self):
        return {**self.__dict__, "_pid": None, "_positions": None, "_offsets": None}

    def __len__(self):
        return len(self.original)

    def __getitem__(self, reference):
        if self._pid != os.getpid():
            self._positions = np.memmap(self.sidecar, mode="r", dtype="<i2")
            self._offsets = np.memmap(
                self.original.paths[0] / "candidate_offsets.bin", mode="r", dtype="<i8"
            )
            self._pid = os.getpid()
        index = reference.index if isinstance(reference, FeedIndex) else int(reference)
        row = dict(self.original[reference])
        positions = self._positions[slice(*self._offsets[index : index + 2])]
        if len(positions) != len(row["item_id"]) or (positions < 0).any():
            raise ValueError(
                "Verified sidecar and candidate row lengths/values differ."
            )
        row["observed_pos"] = positions
        return row


def collate_positions(rows):
    ordinary = [
        {key: value for key, value in row.items() if key != "observed_pos"}
        for row in rows
    ]
    batch = collate_feeds(ordinary)
    positions = torch.full(batch["candidate_mask"].shape, -1, dtype=torch.int16)
    for i, row in enumerate(rows):
        values = np.asarray(row["observed_pos"])
        if len(values) != len(row["item_id"]) or (values < 0).any():
            raise ValueError("Invalid position row at collation.")
        positions[i, : len(values)] = torch.from_numpy(values.copy())
    if not torch.equal(positions >= 0, batch["candidate_mask"]):
        raise ValueError("Position padding and candidate mask differ.")
    return {**batch, "observed_pos": positions}


def position_loader(original, sidecar):
    generator = torch.Generator()
    generator.set_state(original.generator.get_state())
    options = {
        "dataset": PositionDataset(original.dataset, sidecar),
        "batch_sampler": original.batch_sampler,
        "collate_fn": collate_positions,
        "num_workers": original.num_workers,
        "pin_memory": original.pin_memory,
        "generator": generator,
    }
    if original.num_workers:
        options.update(
            persistent_workers=original.persistent_workers,
            prefetch_factor=original.prefetch_factor,
            multiprocessing_context=original.multiprocessing_context,
        )
    return DataLoader(**options)
