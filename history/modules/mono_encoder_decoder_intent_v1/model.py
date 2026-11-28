"""One history memory, four candidate retrieval/competition layers, one score."""

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from avito_ranker.checkpoint import seed_everything
from avito_ranker.layers import Attention, branch_statistics, mlp, token_variation
from avito_ranker.numeric import NumericEncoder

from .config import MonoConfig


def masked(values, mask):
    return values.masked_fill(~mask[..., None], 0)


def branch_metrics(state, update, mask):
    if not mask.any():
        return {"valid_tokens": mask.sum()}
    return branch_statistics(state, update, mask)


class SafeAttention(Attention):
    """Avoid empty softmax without padding ordinary memories or copying their values."""

    def forward(self, query, memory, query_mask, memory_mask):
        nonempty = memory_mask.any(1)
        if memory.shape[1]:
            safe_mask = memory_mask.clone()
            safe_mask[:, 0] |= ~nonempty
        else:
            memory = memory.new_zeros((len(memory), 1, memory.shape[-1]))
            safe_mask = memory_mask.new_ones((len(memory), 1))
        update = super().forward(query, memory, query_mask, safe_mask)
        # After output projection: even a learned output bias cannot invent H0 interest.
        return masked(update, query_mask & nonempty[:, None])


class PrefixAttention(SafeAttention):
    """Newest event is zero: query j may read only original events 0..j."""

    def forward(self, query, memory, query_mask, memory_mask):
        length, width = query.shape[1:]
        if length == 0:
            return query
        if memory.shape[1] != length:
            raise ValueError("Prefix attention is history self-attention only.")
        prefix = torch.ones(
            (length, length), device=query.device, dtype=torch.bool
        ).tril()
        allowed = prefix[None] & memory_mask[:, None, :]
        # Only padding queries can lack a valid prefix. Give softmax a safe key,
        # then erase their complete output, including the output projection bias.
        allowed[:, :, 0] |= ~allowed.any(-1)
        qw, kw, vw = self.qkv.weight.split(width)
        qb, kb, vb = self.qkv.bias.split(width)
        q, k, v = (
            F.linear(query, qw, qb),
            F.linear(memory, kw, kb),
            F.linear(memory, vw, vb),
        )
        q, k, v = [
            x.reshape(len(x), length, self.heads, self.head_width).transpose(1, 2)
            for x in (q, k, v)
        ]
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=allowed[:, None],
            dropout_p=self.dropout if self.training else 0.0,
        )
        if self.collect_diagnostics:
            self._summarize_prefix(q, k, query_mask, memory_mask, allowed)
        merged = attended.transpose(1, 2).reshape(query.shape)
        valid = query_mask & memory_mask.any(1)[:, None]
        return masked(self.output(merged), valid)

    @torch.no_grad()
    def _summarize_prefix(self, q, k, query_mask, memory_mask, allowed):
        lengths = memory_mask.sum(1)
        eligible = ((lengths >= 2) & query_mask.any(1)).nonzero(as_tuple=True)[0]
        self.stats = {"sampled_feeds": lengths.new_tensor(0)}
        if not len(eligible):
            return
        order = eligible[torch.argsort(lengths[eligible], stable=True)]
        selected = order if len(order) == 1 else order[[0, -1]]
        with torch.autocast(device_type=q.device.type, enabled=False):
            logits = q[selected].float() @ k[selected].float().transpose(-2, -1)
            logits = logits / math.sqrt(self.head_width)
            probabilities = logits.masked_fill(
                ~allowed[selected, None], -torch.inf
            ).softmax(-1)
            entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1)
        prefix_count = memory_mask[selected].cumsum(1)
        normalizer = prefix_count.clamp_min(2).float().log()[:, None]
        valid = query_mask[selected, None].expand_as(entropy)
        self.stats = {
            "entropy": (entropy / normalizer)[valid].mean(),
            "max_probability": probabilities.amax(-1)[valid].mean(),
            "sampled_feeds": lengths.new_tensor(len(selected)),
            "memory_length_min": lengths[selected].min(),
            "memory_length_max": lengths[selected].max(),
            "effective_prefix_length_mean": prefix_count[query_mask[selected]]
            .float()
            .mean(),
        }


class HistoryBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.width
        self.norm_attention = nn.LayerNorm(d, eps=1e-5)
        self.norm_ffn = nn.LayerNorm(d, eps=1e-5)
        self.attention = PrefixAttention(d, config.heads, config.dropout)
        self.ffn = mlp([d, config.ffn_width, d], config.dropout)
        self.dropout = nn.Dropout(config.dropout)
        self.collect_diagnostics, self.stats = False, {}

    def forward(self, state, mask):
        normalized = self.norm_attention(state)
        update = self.dropout(self.attention(normalized, normalized, mask, mask))
        if self.collect_diagnostics:
            self.stats = {
                "attention/" + k: v
                for k, v in branch_metrics(state, update, mask).items()
            }
        state = masked(state + update, mask)
        update = self.dropout(self.ffn(self.norm_ffn(state)))
        if self.collect_diagnostics:
            self.stats.update(
                {"ffn/" + k: v for k, v in branch_metrics(state, update, mask).items()}
            )
        return masked(state + update, mask)


class DecoderBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.width
        self.norm_cross = nn.LayerNorm(d, eps=1e-5)
        self.norm_self = nn.LayerNorm(d, eps=1e-5)
        self.norm_ffn = nn.LayerNorm(d, eps=1e-5)
        self.cross_attention = SafeAttention(d, config.heads, config.dropout)
        self.self_attention = SafeAttention(d, config.heads, config.dropout)
        self.ffn = mlp([d, config.ffn_width, d], config.dropout)
        self.dropout = nn.Dropout(config.dropout)
        self.collect_diagnostics, self.stats = False, {}

    def forward(self, state, memory, candidate_mask, history_mask):
        update = self.dropout(
            self.cross_attention(
                self.norm_cross(state), memory, candidate_mask, history_mask
            )
        )
        if self.collect_diagnostics:
            self.stats = {
                "cross/" + k: v
                for k, v in branch_metrics(state, update, candidate_mask).items()
            }
        state = masked(state + update, candidate_mask)
        normalized = self.norm_self(state)
        update = self.dropout(
            self.self_attention(normalized, normalized, candidate_mask, candidate_mask)
        )
        if self.collect_diagnostics:
            self.stats.update(
                {
                    "self/" + k: v
                    for k, v in branch_metrics(state, update, candidate_mask).items()
                }
            )
        state = masked(state + update, candidate_mask)
        update = self.dropout(self.ffn(self.norm_ffn(state)))
        if self.collect_diagnostics:
            self.stats.update(
                {
                    "ffn/" + k: v
                    for k, v in branch_metrics(state, update, candidate_mask).items()
                }
            )
        return masked(state + update, candidate_mask)


class HistoryEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.blocks = nn.ModuleList(
            [HistoryBlock(config) for _ in range(config.history_layers)]
        )
        self.norm = nn.LayerNorm(config.width, eps=1e-5)
        self.collect_diagnostics, self.stats = False, {}

    def forward(self, state, mask):
        for block in self.blocks:
            state = block(state, mask)
        state = masked(self.norm(state), mask)
        if self.collect_diagnostics:
            self.stats = token_variation(state, mask)
        return state


class CandidateDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.blocks = nn.ModuleList(
            [DecoderBlock(config) for _ in range(config.candidate_layers)]
        )
        self.norm = nn.LayerNorm(config.width, eps=1e-5)
        self.collect_diagnostics, self.stats = False, {}

    def forward(self, state, memory, candidate_mask, history_mask):
        for block in self.blocks:
            state = block(state, memory, candidate_mask, history_mask)
        state = masked(self.norm(state), candidate_mask)
        if self.collect_diagnostics:
            self.stats = token_variation(state, candidate_mask)
        return state


def group_projection(before, after):
    return nn.Sequential(
        nn.LayerNorm(before, eps=1e-5),
        nn.Linear(before, after),
        nn.SiLU(),
        nn.LayerNorm(after, eps=1e-5),
    )


class MonoHistoryCandidateRanker(nn.Module):
    def __init__(self, knots, config=None):
        super().__init__()
        self.config = config or MonoConfig()
        c = self.config
        self.category = nn.Embedding(54, 32)
        self.event_type = nn.Embedding(11, 16)
        self.event_source = nn.Embedding(31, 16)
        self.positions = nn.Embedding(c.max_history, 16)
        self.numeric = NumericEncoder(c, knots)
        self.history_input = nn.Linear(213, c.width)
        self.history_input_norm = nn.LayerNorm(c.width, eps=1e-5)
        self.history_encoder = HistoryEncoder(c)
        semantic_width, numeric_width, metadata_width = c.query_widths
        self.semantic_projection = group_projection(512, semantic_width)
        self.numeric_projection = group_projection(c.numeric_width, numeric_width)
        self.metadata_projection = group_projection(43, metadata_width)
        self.candidate_decoder = CandidateDecoder(c)
        if self.numeric.input_width != c.numeric_input_width:
            raise ValueError("The retained numeric input schema changed.")
        self.head = mlp([c.head_input_width, 512, 128, 1], c.dropout)
        self.dropout = nn.Dropout(c.dropout)
        self.collect_diagnostics, self.stats = False, {}
        # Keep the retained numeric encoder's own DCN/MLP/PLE initialization.
        for name, module in self.named_children():
            if name != "numeric":
                module.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def configuration(self):
        return self.config.to_dict()

    def diagnostics(self, enabled):
        for module in self.modules():
            if hasattr(module, "collect_diagnostics"):
                module.collect_diagnostics = enabled
                module.stats = {}

    def _history(self, batch):
        mask = batch["history_mask"]
        positions = torch.arange(mask.shape[1], device=mask.device)
        scale = math.log1p(self.config.max_history)
        ordinal = self.positions(positions)[None].expand(len(mask), -1, -1)
        category = self.category(batch["history_category"].long())
        scalars = torch.stack(
            [
                batch["history_valid"].float(),
                batch["history_aux"][..., 0],
                batch["history_prefix_repeat"] / scale,
                positions.float().log1p()[None].expand_as(mask) / scale,
                batch["history_norm"],
            ],
            dim=-1,
        )
        fields = torch.cat(
            [
                batch["history_vector"],
                category,
                self.event_type(batch["history_type"].long()),
                self.event_source(batch["history_source"].long()),
                ordinal,
                scalars,
            ],
            dim=-1,
        )
        state = self.history_input_norm(self.history_input(fields))
        state = masked(self.dropout(state), mask)
        return self.history_encoder(state, mask), category

    def forward(self, batch, return_taps=False):
        cm, hm = batch["candidate_mask"], batch["history_mask"]
        if self.collect_diagnostics and not cm.any():
            # Synthetic empty-set diagnostics must not ask native numeric code for
            # a mean over zero candidates. Normal training has nonempty feeds.
            self.diagnostics(True)
            self.stats = {"valid_candidates": cm.sum()}
            scores = self.category.weight.new_zeros(cm.shape)
            if return_taps:
                return scores, {
                    "history_category": self.category(batch["history_category"].long()),
                    "candidate_category": self.category(
                        batch["candidate_category"].long()
                    ),
                }
            return scores
        memory, history_category = self._history(batch)
        category = self.category(batch["candidate_category"].long())
        numeric, x0 = self.numeric(batch, category, return_inputs=True)
        item = batch["candidate_vector"]
        user = batch["user_vector"][:, None].expand_as(item)
        item = masked(item, cm & batch["candidate_valid"])
        user = masked(user, cm & batch["user_valid"][:, None])
        pair = batch["pair_valid"] & cm
        semantic = torch.cat(
            [user, item, masked(user * item, pair), masked((user - item).abs(), pair)],
            -1,
        )
        norms = torch.stack(
            [batch["user_norm"][:, None].expand_as(cm), batch["candidate_norm"]], -1
        )
        geometry = batch["candidate_global_cosine"]
        metadata = torch.cat([category, batch["evidence"], geometry, norms], -1)
        local = torch.cat(
            [
                self.semantic_projection(semantic),
                self.numeric_projection(numeric),
                self.metadata_projection(metadata),
            ],
            -1,
        )
        local = masked(self.dropout(local), cm)
        decoded = self.candidate_decoder(local, memory, cm, hm)
        with torch.autocast(device_type=decoded.device.type, enabled=False):
            inputs = torch.cat(
                [
                    decoded.float(),
                    local.float(),
                    numeric.float(),
                    x0.float(),
                    semantic.float(),
                    batch["evidence"].float(),
                    geometry.float(),
                    norms.float(),
                ],
                -1,
            )
            scores = self.head(inputs).squeeze(-1).masked_fill(~cm, 0)
        if self.collect_diagnostics:
            with torch.no_grad():
                self.stats = {
                    "score_std": scores[cm].std(unbiased=False),
                    "local_rms": local[cm].float().square().mean().sqrt(),
                    "decoder_rms": decoded[cm].float().square().mean().sqrt(),
                }
        if return_taps:
            return scores, {
                "history_category": history_category,
                "candidate_category": category,
            }
        return scores


def build_fresh_model(knots, config=None, seed=42):
    """Fresh standalone initialization; no native pretrained state is imported."""
    seed_everything(seed)
    model = MonoHistoryCandidateRanker(knots, config)
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return model, {
        "kind": "fresh standalone prefix-protected mono encoder decoder",
        "seed": seed,
        "configuration": model.configuration(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "state_sha256": digest.hexdigest(),
        "initialization": "New Linear Xavier uniform/zero bias; new Embedding normal0.02; LN one/zero. Native NumericEncoder subtree retains its own seeded DCN/MLP/PLE/summary-table constructor initialization; no matched nativeH tensor initialization claim.",
        "trained_weights_loaded": False,
    }
