"""Ungated pre-LN blocks with fixed depth residual scaling."""

import math

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def branch_statistics(residual, update, mask):
    values = residual[mask].float()
    centered = values - values.mean(-1, keepdim=True)
    delta = update[mask].float()
    delta_centered = delta - delta.mean(-1, keepdim=True)
    rms = values.square().mean().sqrt()
    centered_rms = centered.square().mean().sqrt()
    return {
        "residual_rms": rms,
        "residual_centered_rms": centered_rms,
        "residual_feature_mean_rms": values.mean(-1).square().mean().sqrt(),
        "update_rms": delta.square().mean().sqrt(),
        "update_over_residual": delta.square().mean().sqrt() / rms.clamp_min(1e-12),
        "centered_update_over_residual": (
            delta_centered.square().mean().sqrt() / centered_rms.clamp_min(1e-12)
        ),
    }


@torch.no_grad()
def token_variation(x, mask):
    """Equal-feed mean of within-history dispersion; exclude H<=1."""
    lengths = mask.sum(1)
    eligible = lengths > 1
    result = {"token_variation_feeds": eligible.sum()}
    if not eligible.any():
        return result
    values, valid = x[eligible].float(), mask[eligible]
    count = lengths[eligible, None, None]
    means = (values * valid[..., None]).sum(1, keepdim=True) / count
    centered = (values - means).masked_fill(~valid[..., None], 0)
    centered_rms = (centered.square().sum((1, 2)) / (count.flatten() * x.shape[-1])).sqrt()
    raw = values.masked_fill(~valid[..., None], 0)
    raw_rms = (raw.square().sum((1, 2)) / (count.flatten() * x.shape[-1])).sqrt()
    result["token_variation_rms"] = centered_rms.mean()
    result["token_variation_over_raw"] = (centered_rms / raw_rms.clamp_min(1e-12)).mean()
    return result


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.head_width, self.dropout = heads, width // heads, dropout
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        nn.init.xavier_uniform_(self.qkv.weight)
        nn.init.zeros_(self.qkv.bias)
        nn.init.zeros_(self.output.bias)
        self.collect_diagnostics = False
        self.stats = {}

    def forward(self, query, memory, query_mask, memory_mask, attention_bias=None):
        width = query.shape[-1]
        qw, kw, vw = self.qkv.weight.split(width)
        qb, kb, vb = self.qkv.bias.split(width)
        q, k, v = (
            F.linear(query, qw, qb),
            F.linear(memory, kw, kb),
            F.linear(memory, vw, vb),
        )
        q, k, v = [
            x.reshape(x.shape[0], x.shape[1], self.heads, self.head_width).transpose(1, 2)
            for x in (q, k, v)
        ]
        attention_mask = memory_mask[:, None, None, :]
        if attention_bias is not None:
            attention_mask = attention_bias.to(q.dtype).masked_fill(
                ~memory_mask[:, None, None, :], -torch.inf
            )
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        if self.collect_diagnostics:
            self._summarize(q, k, query_mask, memory_mask, attention_bias)
        merged = attended.transpose(1, 2).reshape(query.shape)
        return self.output(merged).masked_fill(~query_mask[..., None], 0)

    @torch.no_grad()
    def _summarize(self, q, k, query_mask, memory_mask, attention_bias=None):
        # Diagnostic only: shortest/longest eligible memory, before dropout.
        lengths = memory_mask.sum(1)
        eligible = ((lengths >= 2) & query_mask.any(1)).nonzero(as_tuple=True)[0]
        self.stats = {"sampled_feeds": lengths.new_tensor(0)}
        if not len(eligible):
            return
        order = eligible[torch.argsort(lengths[eligible], stable=True)]
        selected = order if len(order) == 1 else order[[0, -1]]
        q, k = q[selected].float(), k[selected].float()
        with torch.autocast(device_type=q.device.type, enabled=False):
            logits = q @ k.transpose(-2, -1) / math.sqrt(self.head_width)
        if attention_bias is not None:
            logits = logits + attention_bias[selected].float()
        probabilities = logits.masked_fill(
            ~memory_mask[selected, None, None, :], -torch.inf
        ).softmax(-1)
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1)
        count = lengths[selected]
        normalizer = count.clamp_min(2).float().log()[:, None, None]
        valid = query_mask[selected, None, :].expand_as(entropy)
        self.stats = {
            "entropy": (entropy / normalizer)[valid].mean().detach(),
            "max_probability": probabilities.amax(-1)[valid].mean().detach(),
            "mass_first1": probabilities[..., :1].sum(-1)[valid].mean().detach(),
            "mass_first10": probabilities[..., :10].sum(-1)[valid].mean().detach(),
            "sampled_feeds": count.new_tensor(len(selected)),
            "memory_length_min": count.min(),
            "memory_length_max": count.max(),
        }


class SwiGLU(nn.Module):
    def __init__(self, width, hidden, dropout):
        super().__init__()
        self.up = nn.Linear(width, hidden, bias=False)
        self.value = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.down(self.dropout(F.silu(self.up(x)) * self.value(x)))


class PlainBlock(nn.Module):
    """Ungated pre-LN residual block; fixed depth scaling is our experiment."""

    def __init__(self, config, residual_scale, track_variation=False):
        super().__init__()
        d = config.width
        self.norm_attention = nn.LayerNorm(d, eps=1e-5)
        self.norm_ffn = nn.LayerNorm(d, eps=1e-5)
        self.attention = Attention(d, config.heads, config.dropout)
        self.ffn = SwiGLU(d, config.ffn_width, config.dropout)
        self.dropout = nn.Dropout(config.dropout)
        self.residual_scale = residual_scale
        self.track_variation = track_variation
        self.collect_diagnostics = False
        self.stats = {}

    def forward(self, x, mask):
        normalized = self.norm_attention(x)
        update = self.residual_scale * self.dropout(
            self.attention(normalized, normalized, mask, mask)
        )
        if self.collect_diagnostics:
            self.stats = {
                "attention/" + key: value
                for key, value in branch_statistics(x, update, mask).items()
            }
        x = x + update
        update = self.residual_scale * self.dropout(self.ffn(self.norm_ffn(x)))
        if self.collect_diagnostics:
            self.stats.update(
                {"ffn/" + key: value for key, value in branch_statistics(x, update, mask).items()}
            )
        x = (x + update).masked_fill(~mask[..., None], 0)
        if self.collect_diagnostics:
            with torch.no_grad():
                self.stats["activation_rms"] = x[mask].float().square().mean().sqrt()
                if self.track_variation:
                    self.stats.update(token_variation(x, mask))
        return x


class Encoder(nn.Module):
    def __init__(self, config, depth, track_variation=False):
        super().__init__()
        # Keeps branch magnitude information; this is not a hard amplitude bound.
        residual_scale = 1 / math.sqrt(2 * depth)
        self.blocks = nn.ModuleList(
            [PlainBlock(config, residual_scale, track_variation) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(config.width, eps=1e-5)
        self.track_variation = track_variation
        self.collect_diagnostics = False
        self.stats = {}

    def forward(self, x, mask):
        for block in self.blocks:
            x = block(x, mask)
        x = self.norm(x).masked_fill(~mask[..., None], 0)
        if self.collect_diagnostics and self.track_variation:
            self.stats = token_variation(x, mask)
        return x


class DirectHistory(nn.Module):
    """Normalize provided event-plus-age tokens without mixing history positions."""

    def __init__(self, config):
        super().__init__()
        # Retain the original final-history LayerNorm name and initialization.
        self.norm = nn.LayerNorm(config.width, eps=1e-5)
        self.collect_diagnostics = False
        self.stats = {}

    def forward(self, x, mask):
        x = self.norm(x).masked_fill(~mask[..., None], 0)
        if self.collect_diagnostics:
            self.stats = token_variation(x, mask)
        return x


def mlp(dimensions, dropout=0.0):
    layers = []
    for i, (before, after) in enumerate(zip(dimensions[:-1], dimensions[1:])):  # noqa: RUF007
        layers.append(nn.Linear(before, after))
        if i < len(dimensions) - 2:
            layers.extend([nn.SiLU(), nn.Dropout(dropout)])
    return nn.Sequential(*layers)
