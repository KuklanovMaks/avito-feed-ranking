"""Pre-LN gated blocks and ordinary softmax attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F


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
        # Diagnostic only: at most two feeds, before attention dropout.
        q, k = q[:2].float(), k[:2].float()
        with torch.autocast(device_type=q.device.type, enabled=False):
            logits = q @ k.transpose(-2, -1) / math.sqrt(self.head_width)
        probabilities = logits.masked_fill(~memory_mask[:2, None, None, :], -torch.inf).softmax(-1)
        entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1)
        count = memory_mask[:2].sum(-1)
        normalizer = count.clamp_min(2).float().log()[:, None, None]
        valid = query_mask[:2, None, :].expand_as(entropy)
        self.stats = {
            "entropy": (entropy / normalizer)[valid].mean().detach(),
            "max_probability": probabilities.amax(-1)[valid].mean().detach(),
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
    def __init__(self, config):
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

    def forward(self, x, mask):
        normalized = self.norm_attention(x)
        gate_a = self.gate_attention(x).sigmoid()
        x = x + gate_a * self.dropout(self.attention(normalized, normalized, mask, mask))
        gate_f = self.gate_ffn(x).sigmoid()
        x = x + gate_f * self.dropout(self.ffn(self.norm_ffn(x)))
        x = x.masked_fill(~mask[..., None], 0)
        if self.collect_diagnostics:
            with torch.no_grad():
                gates = torch.cat([gate_a[mask], gate_f[mask]]).float()
                self.stats = {
                    "activation_rms": x[mask].float().square().mean().sqrt(),
                    "gate_mean": gates.mean(),
                    "gate_saturation": ((gates < 0.05) | (gates > 0.95)).float().mean(),
                }
        return x


class Encoder(nn.Module):
    def __init__(self, config, depth):
        super().__init__()
        self.blocks = nn.ModuleList([GatedBlock(config) for _ in range(depth)])
        self.norm = nn.LayerNorm(config.width, eps=1e-5)

    def forward(self, x, mask):
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x).masked_fill(~mask[..., None], 0)


def mlp(dimensions, dropout=0.0):
    layers = []
    for i, (before, after) in enumerate(zip(dimensions[:-1], dimensions[1:])):
        layers.append(nn.Linear(before, after))
        if i < len(dimensions) - 2:
            layers.extend([nn.SiLU(), nn.Dropout(dropout)])
    return nn.Sequential(*layers)
