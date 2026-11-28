"""Pre-LN gated blocks and ordinary softmax attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def normalize_branch(branch, scale):
    """Bound each token's branch RMS before gating; retain its original dtype."""
    if scale is None:
        return branch
    with torch.autocast(device_type=branch.device.type, enabled=False):
        values = branch.float()
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
        return (normalized * scale).to(branch.dtype)


@torch.no_grad()
def branch_statistics(residual, update, logits, gate, mask):
    values = residual[mask].float()
    centered = values - values.mean(-1, keepdim=True)
    rms = values.square().mean().sqrt()
    gates = gate[mask].float()
    return {
        "residual_rms": rms,
        "residual_centered_rms": centered.square().mean().sqrt(),
        "residual_feature_mean_rms": values.mean(-1).square().mean().sqrt(),
        "gate_close": (gates < 0.05).float().mean(),
        "gate_open": (gates > 0.95).float().mean(),
        "gate_exact_zero": (gates == 0).float().mean(),
        "gate_exact_one": (gates == 1).float().mean(),
        "gate_derivative": (gates * (1 - gates)).mean(),
        "gate_logit_rms": logits[mask].float().square().mean().sqrt(),
        "update_over_residual": (
            update[mask].float().square().mean().sqrt() / rms.clamp_min(1e-12)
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

    def forward(self, query, memory, query_mask, memory_mask):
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
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=memory_mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        if self.collect_diagnostics:
            self._summarize(q, k, query_mask, memory_mask)
        merged = attended.transpose(1, 2).reshape(query.shape)
        return self.output(merged).masked_fill(~query_mask[..., None], 0)

    @torch.no_grad()
    def _summarize(self, q, k, query_mask, memory_mask):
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


class GatedBlock(nn.Module):
    def __init__(self, config, branch_scale=None, track_variation=False):
        super().__init__()
        d = config.width
        self.norm_attention = nn.LayerNorm(d, eps=1e-5)
        self.norm_ffn = nn.LayerNorm(d, eps=1e-5)
        self.attention = Attention(d, config.heads, config.dropout)
        self.ffn = SwiGLU(d, config.ffn_width, config.dropout)
        self.gate_attention = nn.Linear(d, d)
        self.gate_ffn = nn.Linear(d, d)
        self.dropout = nn.Dropout(config.dropout)
        for gate in (self.gate_attention, self.gate_ffn):
            nn.init.zeros_(gate.weight)
            nn.init.zeros_(gate.bias)
        self.collect_diagnostics = False
        self.stats = {}
        self.gate_input = config.gate_input
        self.branch_scale = branch_scale
        self.track_variation = track_variation

    def forward(self, x, mask):
        normalized = self.norm_attention(x)
        logits_a = self.gate_attention(normalized if self.gate_input == "pre_norm" else x)
        gate_a = logits_a.sigmoid()
        branch = normalize_branch(
            self.attention(normalized, normalized, mask, mask), self.branch_scale
        )
        update = gate_a * self.dropout(branch)
        if self.collect_diagnostics:
            self.stats = {
                "attention/" + key: value
                for key, value in branch_statistics(x, update, logits_a, gate_a, mask).items()
            }
        x = x + update
        normalized = self.norm_ffn(x)
        logits_f = self.gate_ffn(normalized if self.gate_input == "pre_norm" else x)
        gate_f = logits_f.sigmoid()
        branch = normalize_branch(self.ffn(normalized), self.branch_scale)
        update = gate_f * self.dropout(branch)
        if self.collect_diagnostics:
            self.stats.update({
                "ffn/" + key: value
                for key, value in branch_statistics(x, update, logits_f, gate_f, mask).items()
            })
        x = x + update
        x = x.masked_fill(~mask[..., None], 0)
        if self.collect_diagnostics:
            with torch.no_grad():
                gates = torch.cat([gate_a[mask], gate_f[mask]]).float()
                self.stats.update(
                    {
                        "activation_rms": x[mask].float().square().mean().sqrt(),
                        "gate_mean": gates.mean(),
                        "gate_saturation": ((gates < 0.05) | (gates > 0.95)).float().mean(),
                    }
                )
                if self.track_variation:
                    self.stats.update(token_variation(x, mask))
        return x


class Encoder(nn.Module):
    def __init__(self, config, depth, branch_scale=None, track_variation=False):
        super().__init__()
        self.blocks = nn.ModuleList(
            [GatedBlock(config, branch_scale, track_variation) for _ in range(depth)]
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


def mlp(dimensions, dropout=0.0):
    layers = []
    for i, (before, after) in enumerate(zip(dimensions[:-1], dimensions[1:])):
        layers.append(nn.Linear(before, after))
        if i < len(dimensions) - 2:
            layers.extend([nn.SiLU(), nn.Dropout(dropout)])
    return nn.Sequential(*layers)
