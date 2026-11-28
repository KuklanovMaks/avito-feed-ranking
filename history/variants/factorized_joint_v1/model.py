"""Three matched ranking architectures with different routes to the score."""

from dataclasses import asdict, replace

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
        self.candidate_adapter = mlp(
            [128 + c.width + 256 + c.numeric_width, c.width, c.width]
        )
        self.query_norm = nn.LayerNorm(c.width, eps=1e-5)
        self.readout = Attention(c.width, c.heads, c.dropout)
        self.null_history = nn.Parameter(torch.zeros(c.width))
        if c.routing_mode == "late_compact":
            context = replace(c, width=256, heads=8, ffn_width=1024, candidate_layers=2)
            self.context_projection = nn.Sequential(
                nn.LayerNorm(c.width, eps=1e-5), nn.Linear(c.width, context.width)
            )
            self.candidate_encoder = Encoder(context, context.candidate_layers)
            self.context_head = nn.Sequential(
                nn.Linear(context.width + c.numeric_width + 6, 128),
                nn.SiLU(),
                nn.Dropout(c.dropout),
                nn.Linear(128, 1, bias=False),
            )
            nn.init.zeros_(self.context_head[-1].weight)
            head_input = (
                2 * c.width + c.numeric_width + 6 + self.numeric.input_width + 512
            )
        else:
            self.candidate_encoder = Encoder(c, c.candidate_layers)
            head_input = (
                c.width + c.numeric_width + 6 + (c.width if c.local_skip else 0)
            )
        self.head = mlp([head_input, *c.head_hidden, 1], c.dropout)
        nn.init.zeros_(self.head[-1].bias)
        if c.routing_mode == "history_direct":
            self.history_to_head = nn.Linear(c.width, c.head_hidden[0], bias=False)
            nn.init.zeros_(self.history_to_head.weight)
        self.dropout = nn.Dropout(c.dropout)
        self.stats = {}
        self.collect_diagnostics = False
        if c.signal_mode in {"factorized_history", "factorized_joint"}:
            from .history_readout import FactorizedHistoryReadout

            self.factorized_history = FactorizedHistoryReadout(c)
            for name in (
                "event_type",
                "event_source",
                "positions",
                "event_mlp",
                "history_encoder",
                "query_norm",
                "readout",
            ):
                delattr(self, name)
        if c.signal_mode in {"field_numeric", "factorized_joint"}:
            from .field_numeric import FieldNumericEncoder

            self.numeric = FieldNumericEncoder(c, knots)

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
        ci = ci.masked_fill(~batch["candidate_valid"][..., None], 0)
        category = self.category(batch["candidate_category"].long())
        separate_history = self.config.signal_mode in {
            "factorized_history",
            "factorized_joint",
        }
        hi = history_category = event = positions = None
        if not separate_history or return_taps:
            hi = F.silu(self.item_adapter(batch["history_vector"]))
            hi = hi.masked_fill(~batch["history_valid"][..., None], 0)
            history_category = self.category(batch["history_category"].long())
        nonempty = hm.any(1)
        if not separate_history:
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
            memory = torch.zeros_like(history)
            if nonempty.any():
                memory[nonempty] = self.history_encoder(history[nonempty], hm[nonempty])
        if self.config.routing_mode == "late_compact":
            numeric, numeric_inputs = self.numeric(batch, category, return_inputs=True)
        else:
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
        if separate_history:
            retrieved = self.factorized_history(batch, numeric)
            update = torch.where(nonempty[:, None, None], retrieved, update)
        elif nonempty.any():
            retrieved = self.readout(
                self.query_norm(candidate[nonempty]),
                memory[nonempty],
                cm[nonempty],
                hm[nonempty],
            )
            update[nonempty] = retrieved.to(update.dtype)
        history_update = self.dropout(update)
        candidate = candidate + history_update
        context_input = candidate.masked_fill(~cm[..., None], 0)
        if self.config.routing_mode == "late_compact":
            context_input = self.context_projection(context_input).masked_fill(
                ~cm[..., None], 0
            )
        context = self.candidate_encoder(context_input, cm)
        with torch.autocast(device_type=context.device.type, enabled=False):
            if self.config.routing_mode == "late_compact":
                # Preserve each local signal until the first scoring nonlinearity.
                raw_user = u.expand_as(i).masked_fill(
                    ~(batch["user_valid"][:, None] & cm)[..., None], 0
                )
                raw_item = i.masked_fill(~(batch["candidate_valid"] & cm)[..., None], 0)
                semantic = torch.cat([raw_user, raw_item, product, difference], dim=-1)
                semantic = semantic.masked_fill(~cm[..., None], 0)
                inputs = torch.cat(
                    [
                        local_candidate.float(),
                        history_update.float(),
                        numeric.float(),
                        batch["evidence"],
                        numeric_inputs.float(),
                        semantic.float(),
                    ],
                    dim=-1,
                )
                context_inputs = torch.cat(
                    [context.float(), numeric.float(), batch["evidence"]], -1
                )
                scores = self.head(inputs) + self.context_head(context_inputs)
            else:
                head_parts = [context.float()]
                if self.config.local_skip:
                    head_parts.append(local_candidate.float())
                head_parts.extend([numeric.float(), batch["evidence"]])
                inputs = torch.cat(head_parts, dim=-1)
                if self.config.routing_mode == "history_direct":
                    hidden = self.head[0](inputs) + self.history_to_head(
                        history_update.float()
                    )
                    for layer in self.head[1:]:
                        hidden = layer(hidden)
                    scores = hidden
                else:
                    scores = self.head(inputs)
            scores = scores.squeeze(-1).masked_fill(~cm, 0)
        if self.collect_diagnostics:
            with torch.no_grad():
                self.stats = {
                    "score_std": scores[cm].std(unbiased=False),
                    "candidate_rms": candidate[cm].float().square().mean().sqrt(),
                    "local_candidate_rms": local_candidate[cm]
                    .float()
                    .square()
                    .mean()
                    .sqrt(),
                    "history_readout_rms": history_update[cm]
                    .float()
                    .square()
                    .mean()
                    .sqrt(),
                    "context_rms": context[cm].float().square().mean().sqrt(),
                    "numeric_rms": numeric[cm].float().square().mean().sqrt(),
                }
                if self.config.routing_mode == "late_compact":
                    self.stats["raw_semantic_rms"] = semantic[cm].square().mean().sqrt()
                    self.stats["numeric_input_rms"] = (
                        numeric_inputs[cm].square().mean().sqrt()
                    )
                if hm.any() and event is not None:
                    self.stats["event_content_rms"] = (
                        event[hm].float().square().mean().sqrt()
                    )
                    self.stats["position_rms"] = (
                        positions.float().square().mean().sqrt()
                    )
        if return_taps:
            return scores, {
                "history": hi,
                "candidate": ci,
                "history_category": history_category,
                "candidate_category": category,
            }
        return scores
