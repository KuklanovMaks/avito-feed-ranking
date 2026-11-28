"""Uniform feed sampling, followed by packing inside each optimizer step."""

import math

import numpy as np
from torch.utils.data import Sampler

from .data import FeedIndex


class FeedBatchSampler(Sampler):
    def __init__(
        self,
        dataset,
        logical_batch=128,
        micro_batch=32,
        attention_budget=12_000_000,
        seed=42,
        training=True,
        indices=None,
    ):
        self.dataset = dataset
        self.logical_batch = logical_batch
        self.micro_batch = micro_batch
        self.attention_budget = attention_budget
        self.seed = seed
        self.training = training
        self.indices = np.asarray(
            indices
            if indices is not None
            else dataset.eligible
            if training
            else np.arange(len(dataset)),
            dtype=np.int64,
        )
        if self.indices.ndim != 1 or len(np.unique(self.indices)) != len(self.indices):
            raise ValueError("Feed indices must be a unique one-dimensional selection.")
        if ((self.indices < 0) | (self.indices >= len(dataset))).any():
            raise ValueError("Feed index outside the dataset.")
        if training and not np.isin(self.indices, dataset.eligible).all():
            raise ValueError("Training batches must contain only informative feeds.")
        self.epoch = 0
        self.start_group = 0

    @property
    def groups_per_epoch(self):
        return math.ceil(len(self.indices) / self.logical_batch)

    def set_epoch(self, epoch, start_group=0):
        self.epoch, self.start_group = epoch, start_group

    def _pack(self, indices):
        h = self.dataset.history_lengths
        m = self.dataset.candidate_lengths
        # Sorting changes physical packing only, never logical group membership.
        order = np.lexsort((m[indices], h[indices]))
        pending, max_h, max_m = [], 1, 1
        for index in indices[order]:
            next_h, next_m = max(max_h, int(h[index]), 1), max(max_m, int(m[index]))
            cost = (len(pending) + 1) * (4 * next_h**2 + next_h * next_m + 2 * next_m**2)
            if pending and (len(pending) == self.micro_batch or cost > self.attention_budget):
                yield pending
                pending, max_h, max_m = [], 1, 1
            pending.append(int(index))
            max_h, max_m = max(max_h, int(h[index]), 1), max(max_m, int(m[index]))
        if pending:
            yield pending

    def __iter__(self):
        order = self.indices.copy()
        if self.training:
            np.random.default_rng(self.seed + self.epoch).shuffle(order)
        for group in range(self.start_group, self.groups_per_epoch):
            indices = order[group * self.logical_batch : (group + 1) * self.logical_batch]
            batches = list(self._pack(indices))
            for i, batch in enumerate(batches):
                yield [
                    FeedIndex(index, group, len(indices), i == len(batches) - 1) for index in batch
                ]
