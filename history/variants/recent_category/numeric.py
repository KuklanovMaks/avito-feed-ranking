"""Author PLE embeddings, two full-matrix DCNv2 layers and a parallel MLP."""

import torch
from rtdl_num_embeddings import PiecewiseLinearEmbeddings
from torch import nn

from .layers import mlp


def recent_category_features(batch):
    """Fixed ordinal decay; unknown codes do not collapse original event ages."""
    category = batch["history_category"].long()
    candidate = batch["candidate_category"].long()
    with torch.autocast(device_type=category.device.type, enabled=False):
        age = torch.arange(category.shape[1], device=category.device, dtype=torch.float32)
        known = batch["history_mask"] & (category > 0)
        weights = known.float() / (age + 1)[None, :]
        total = weights.sum(1)
        mass = weights.new_zeros((len(category), 54))
        mass.scatter_add_(1, category, weights)
        available = batch["candidate_mask"] & (candidate > 0) & (total[:, None] > 0)
        share = mass.gather(1, candidate) / total.clamp_min(1e-12)[:, None]
        share = share.clamp(0, 1).masked_fill(~available, 0)
        return torch.stack([share, available.float()], dim=-1)


class FeatureEmbeddings(nn.Module):
    def __init__(self, edges, width):
        super().__init__()
        active = [i for i, values in enumerate(edges) if len(values) >= 2]
        self.features, self.width = len(edges), width
        self.register_buffer("active", torch.tensor(active, dtype=torch.long))
        self.register_buffer(
            "first", torch.tensor([edges[i][0] for i in active], dtype=torch.float32)
        )
        self.register_buffer(
            "last", torch.tensor([edges[i][-1] for i in active], dtype=torch.float32)
        )
        self.ple = (
            PiecewiseLinearEmbeddings(
                [torch.tensor(edges[i], dtype=torch.float32) for i in active],
                d_embedding=width,
                activation=False,
                version="A",
            )
            if active
            else None
        )
        self.collect_diagnostics = False
        self.stats = {}

    def forward(self, values, available):
        with torch.autocast(device_type=values.device.type, enabled=False):
            output = values.new_zeros((len(values), self.features, self.width), dtype=torch.float32)
            if self.ple is None:
                return output.flatten(1)
            present = available[:, self.active]
            selected = values[:, self.active].float()
            safe = torch.where(present, selected, self.first)
            encoded = self.ple(safe).masked_fill(~present[..., None], 0)
            output[:, self.active] = encoded
            if self.collect_diagnostics:
                with torch.no_grad():
                    outside = ((selected < self.first) | (selected > self.last)) & present
                    self.stats = {
                        "outside_knots_fraction": outside.sum() / present.sum().clamp_min(1),
                        "embedding_rms": encoded.float().square().mean().sqrt(),
                    }
            return output.flatten(1)


class NumericEncoder(nn.Module):
    def __init__(self, config, knots):
        super().__init__()
        self.candidate_ple = FeatureEmbeddings(knots["edges"][:16], config.ple_width)
        self.shared_ple = FeatureEmbeddings(knots["edges"][16:], config.ple_width)
        width = 23 * config.ple_width + 30 + 32
        self.event_summary = config.event_summary
        self.drop_f4 = config.drop_f4
        self.recent_category = config.recent_category
        tail_width = 2 if config.recent_category else 0
        if self.event_summary:
            width += 32
        self.cross = nn.ModuleList([nn.Linear(width, width) for _ in range(2)])
        self.deep = mlp(
            [width + tail_width, config.numeric_hidden, config.numeric_width], config.dropout
        )
        self.fusion = nn.Linear(width + config.numeric_width + tail_width, config.numeric_width)
        if self.event_summary:
            self.summary_type = nn.Embedding(11, 16)
            self.summary_source = nn.Embedding(31, 16)
            nn.init.normal_(self.summary_type.weight, std=0.02)
            nn.init.normal_(self.summary_source.weight, std=0.02)
        self.collect_diagnostics = False
        self.stats = {}

    def category_event_summary(self, batch, owners, candidate_categories):
        """Mean type/source embeddings for each candidate's known category."""
        categories = batch["history_category"].long()
        valid = batch["history_mask"] & (categories > 0)
        events = torch.cat(
            [
                self.summary_type(batch["history_type"].long()),
                self.summary_source(batch["history_source"].long()),
            ],
            dim=-1,
        ).float()
        events = events.masked_fill(~valid[..., None], 0)
        sums = events.new_zeros((len(categories), 54, 32))
        sums.scatter_add_(1, categories[..., None].expand_as(events), events)
        counts = events.new_zeros((len(categories), 54))
        counts.scatter_add_(1, categories, valid.float())
        means = sums / counts.clamp_min(1)[..., None]
        summary = means[owners, candidate_categories]
        return summary.masked_fill((candidate_categories == 0)[:, None], 0)

    def forward(self, batch, category):
        mask = batch["candidate_mask"]
        candidate = batch["candidate_numeric"][mask]
        shared = batch["shared_numeric"]
        available = batch["candidate_available"][mask]
        if self.drop_f4:
            # Boolean indexing above gives a local copy; prepared inputs stay intact.
            candidate[:, (3, 8)] = 0
            available = available.clone()
            available[:, (3, 8)] = False
        ce = self.candidate_ple(candidate[:, :16], available)
        se = self.shared_ple(shared[:, :7], batch["shared_available"])
        owners = mask.nonzero(as_tuple=True)[0]
        x0 = torch.cat([ce, se[owners], candidate, shared[owners], category[mask].float()], dim=-1)
        if self.event_summary:
            summary = self.category_event_summary(
                batch, owners, batch["candidate_category"][mask].long()
            )
            x0 = torch.cat([x0, summary], dim=-1)
        with torch.autocast(device_type=x0.device.type, enabled=False):
            cross = x0.float()
            for layer in self.cross:
                cross = cross + x0 * layer(cross)
        tail = recent_category_features(batch)[mask] if self.recent_category else None
        deep = self.deep(torch.cat([x0, tail], dim=-1) if tail is not None else x0)
        fusion = [cross, deep.float()]
        if tail is not None:
            fusion.append(tail)
        encoded = self.fusion(torch.cat(fusion, dim=-1))
        output = encoded.new_zeros((*mask.shape, encoded.shape[-1]))
        output[mask] = encoded
        if self.collect_diagnostics:
            with torch.no_grad():
                self.stats = {
                    "input_rms": x0.square().mean().sqrt(),
                    "cross_rms": cross.square().mean().sqrt(),
                    "output_rms": encoded.float().square().mean().sqrt(),
                }
        return output
