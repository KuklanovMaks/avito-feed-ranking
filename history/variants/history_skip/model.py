"""One joint ranker: history -> readout -> candidate context -> scalar score."""

from dataclasses import asdict

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig
from .layers import Attention, DirectHistory, Encoder, mlp
from .numeric import NumericEncoder


class FeedRanker(nn.Module):
    def __init__(self, knots, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config
        self.item_adapter = nn.Linear(128, 128)
        self.user_adapter = nn.Linear(128, c.width)
        self.category = nn.Embedding(54, 32)
        self.event_type = nn.Embedding(11, 16)
        self.event_source = nn.Embedding(31, 16)
        self.positions = nn.Embedding(c.max_history, c.width)
        for table in (
            self.category,
            self.event_type,
            self.event_source,
            self.positions,
        ):
            nn.init.normal_(table.weight, std=0.02)
        self.event_mlp = mlp([195, c.width, c.width])
        self.history_encoder = (
            DirectHistory(c)
            if c.history_layers == 0
            else Encoder(c, c.history_layers, track_variation=True)
        )
        self.numeric = NumericEncoder(c, knots)
        self.candidate_adapter = mlp([128 + c.width + 256 + c.numeric_width, c.width, c.width])
        self.query_norm = nn.LayerNorm(c.width, eps=1e-5)
        self.readout = Attention(c.width, c.heads, c.dropout)
        self.null_history = nn.Parameter(torch.zeros(c.width))
        self.candidate_encoder = Encoder(c, c.candidate_layers)
        head_input = c.width + c.numeric_width + 6 + (c.width if c.local_skip else 0)
        head_input += c.width if c.history_skip else 0
        self.head = mlp([head_input, *c.head_hidden, 1], c.dropout)
        nn.init.zeros_(self.head[-1].bias)
        if c.history_skip:
            nn.init.zeros_(self.head[0].weight[:, -c.width :])
        self.dropout = nn.Dropout(c.dropout)
        self.stats = {}
        self.collect_diagnostics = False

    def configuration(self):
        return asdict(self.config)

    def diagnostics(self, enabled):
        for module in self.modules():
            if hasattr(module, "collect_diagnostics"):
                module.collect_diagnostics = enabled
                module.stats = {}

    def forward(self, batch, return_taps=False):
        cm, hm = batch["candidate_mask"], batch["history_mask"]
        ci = F.silu(self.item_adapter(batch["candidate_vector"]))
        hi = F.silu(self.item_adapter(batch["history_vector"]))
        ci = ci.masked_fill(~batch["candidate_valid"][..., None], 0)
        hi = hi.masked_fill(~batch["history_valid"][..., None], 0)
        category = self.category(batch["candidate_category"].long())
        history_category = self.category(batch["history_category"].long())
        event = torch.cat(
            [
                hi,
                history_category,
                self.event_type(batch["history_type"].long()),
                self.event_source(batch["history_source"].long()),
                batch["history_valid"][..., None].float(),
                batch["history_aux"],
            ],
            dim=-1,
        )
        event = self.event_mlp(event)
        positions = self.positions(torch.arange(hm.shape[1], device=hm.device))
        history = self.dropout(event + positions).masked_fill(~hm[..., None], 0)
        nonempty = hm.any(1)
        memory = torch.zeros_like(history)
        if nonempty.any():
            memory[nonempty] = self.history_encoder(history[nonempty], hm[nonempty])
        numeric = self.numeric(batch, category)
        user = F.silu(self.user_adapter(batch["user_vector"]))
        user = user.masked_fill(~batch["user_valid"][:, None], 0)
        u, i = batch["user_vector"][:, None], batch["candidate_vector"]
        joint = batch["pair_valid"][..., None]
        product = (u * i).masked_fill(~joint, 0)
        difference = (u - i).abs().masked_fill(~joint, 0)
        candidate = self.candidate_adapter(
            torch.cat(
                [
                    ci,
                    user[:, None].expand(-1, cm.shape[1], -1),
                    product,
                    difference,
                    numeric,
                ],
                dim=-1,
            )
        )
        local_candidate = candidate
        update = self.null_history.expand_as(candidate).clone()
        if nonempty.any():
            retrieved = self.readout(
                self.query_norm(candidate[nonempty]),
                memory[nonempty],
                cm[nonempty],
                hm[nonempty],
            )
            update[nonempty] = retrieved.to(update.dtype)
        candidate = candidate + self.dropout(update)
        context = self.candidate_encoder(candidate.masked_fill(~cm[..., None], 0), cm)
        with torch.autocast(device_type=context.device.type, enabled=False):
            head_parts = [context.float()]
            if self.config.local_skip:
                head_parts.append(local_candidate.float())
            head_parts.extend([numeric.float(), batch["evidence"]])
            if self.config.history_skip:
                direct_history = update.masked_fill(~nonempty[:, None, None], 0)
                head_parts.append(direct_history.float())
            inputs = torch.cat(head_parts, dim=-1)
            scores = self.head(inputs).squeeze(-1).masked_fill(~cm, 0)
        if self.collect_diagnostics:
            with torch.no_grad():
                self.stats = {
                    "score_std": scores[cm].std(unbiased=False),
                    "candidate_rms": candidate[cm].float().square().mean().sqrt(),
                    "numeric_rms": numeric[cm].float().square().mean().sqrt(),
                }
                if hm.any():
                    self.stats["event_content_rms"] = event[hm].float().square().mean().sqrt()
                    self.stats["position_rms"] = positions.float().square().mean().sqrt()
        if return_taps:
            return scores, {
                "history": hi,
                "candidate": ci,
                "history_category": history_category,
                "candidate_category": category,
            }
        return scores
