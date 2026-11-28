"""Candidate-conditioned history pooling with separate selection and value fields."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class FactorizedHistoryReadout(nn.Module):
    """Keep supplied semantics and event fields separate until weighted pooling.

    Four learned relevance gates expose both conditional means and activation
    mass. This is a new readout family, not a DIN implementation or an auxiliary
    loss. Empty histories return zero; the caller supplies its learned null token.
    """

    heads = 4
    head_width = 32
    value_width = 244

    def __init__(self, config):
        super().__init__()
        self.max_history = config.max_history
        self.output_width = config.width
        self.log_history_scale = math.log1p(config.max_history)
        self.category = nn.Embedding(54, 32)
        self.event_type = nn.Embedding(11, 16)
        self.event_source = nn.Embedding(31, 16)
        self.positions = nn.Embedding(config.max_history, 16)
        for table in (
            self.category,
            self.event_type,
            self.event_source,
            self.positions,
        ):
            nn.init.normal_(table.weight, std=0.02)

        attention_width = self.heads * self.head_width
        self.semantic_query = nn.Linear(128, attention_width, bias=False)
        self.semantic_key = nn.Linear(128, attention_width, bias=False)
        self.metadata_query = nn.Linear(290 + config.numeric_width, attention_width)
        self.metadata_key = nn.Linear(84, attention_width)
        self.raw_similarity_weight = nn.Parameter(torch.zeros(self.heads))
        self.gate_bias = nn.Parameter(torch.full((self.heads,), -2.0))
        self.weight_dropout = nn.Dropout(config.dropout)
        self.output = nn.Linear(self.heads * (self.value_width + 1) + 1, config.width)
        nn.init.zeros_(self.output.bias)
        self.collect_diagnostics = False
        self.stats = {}
        self.intent = None
        if config.history_intent != "none":
            from .history_intent import HistoryIntent

            # New parameters must not advance the shared/dropout CPU RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.intent = HistoryIntent(config.history_intent)

    def _heads(self, values):
        return values.reshape(*values.shape[:2], self.heads, self.head_width).transpose(
            1, 2
        )

    def _history_fields(self, batch, history):
        mask = batch["history_mask"]
        positions = torch.arange(mask.shape[1], device=mask.device)
        age = positions.float().log1p() / self.log_history_scale
        age = age[None, :, None].expand(len(mask), -1, -1)
        position = self.positions(positions)[None].expand(len(mask), -1, -1)
        auxiliary = batch["history_aux"].float()
        scalars = torch.cat(
            [
                batch["history_valid"][..., None].float(),
                auxiliary[..., :1],
                auxiliary[..., 1:2] / self.log_history_scale,
                age,
            ],
            dim=-1,
        )
        category = batch["history_category"].long()
        event_type = batch["history_type"].long()
        event_source = batch["history_source"].long()
        metadata = torch.cat(
            [
                self.category(category),
                self.event_type(event_type),
                self.event_source(event_source),
                position,
                scalars,
            ],
            dim=-1,
        ).masked_fill(~mask[..., None], 0)
        # Unknown code zero remains a real value. Only history_mask marks padding.
        values = torch.cat(
            [
                history,
                F.one_hot(category, 54).float(),
                F.one_hot(event_type, 11).float(),
                F.one_hot(event_source, 31).float(),
                position,
                scalars,
            ],
            dim=-1,
        ).masked_fill(~mask[..., None], 0)
        return metadata, values

    def forward(self, batch, numeric):
        cm, hm = batch["candidate_mask"], batch["history_mask"]
        candidate = batch["candidate_vector"].masked_fill(
            ~(batch["candidate_valid"] & cm)[..., None], 0
        )
        history = batch["history_vector"].masked_fill(
            ~(batch["history_valid"] & hm)[..., None], 0
        )
        user = batch["user_vector"].masked_fill(~batch["user_valid"][..., None], 0)
        metadata, values = self._history_fields(batch, history)
        query = torch.cat(
            [
                candidate,
                user[:, None].expand(-1, cm.shape[1], -1),
                self.category(batch["candidate_category"].long()),
                numeric,
                batch["candidate_valid"][..., None].float(),
                batch["user_valid"][:, None, None].expand(-1, cm.shape[1], -1).float(),
            ],
            dim=-1,
        ).masked_fill(~cm[..., None], 0)
        sq, sk = (
            self._heads(self.semantic_query(candidate)),
            self._heads(self.semantic_key(history)),
        )
        mq, mk = (
            self._heads(self.metadata_query(query)),
            self._heads(self.metadata_key(metadata)),
        )
        if self.intent is not None:
            residual = self.intent(values, hm)
            sq = sq + self._heads(residual[:, None, :128]).to(sq.dtype)
            mq = mq + self._heads(residual[:, None, 128:]).to(mq.dtype)
        semantic = (sq @ sk.transpose(-2, -1)).float() / math.sqrt(self.head_width)
        behavior = (mq @ mk.transpose(-2, -1)).float() / math.sqrt(self.head_width)
        # Raw vectors are unit-normalized by prepare_batch. Missing vectors are zero.
        cosine = (candidate @ history.transpose(-2, -1)).float()
        with torch.autocast(device_type=cosine.device.type, enabled=False):
            logits = semantic + behavior + self.gate_bias[None, :, None, None]
            logits = logits + (
                self.raw_similarity_weight[None, :, None, None]
                * math.sqrt(128)
                * cosine[:, None]
            )
            valid_pairs = cm[:, None, :, None] & hm[:, None, None, :]
            weights = logits.sigmoid().masked_fill(~valid_pairs, 0)
            mass = weights.sum(-1)

        # Dropout affects pooled values, not the explicitly reported evidence mass.
        weighted = self.weight_dropout(weights)
        pooled = (weighted @ values[:, None]).float() / mass.clamp_min(1e-6)[..., None]
        pooled = pooled.transpose(1, 2).flatten(2)
        log_mass = mass.log1p().transpose(1, 2) / self.log_history_scale
        log_length = hm.sum(1).float().log1p() / self.log_history_scale
        readout = torch.cat(
            [pooled, log_mass, log_length[:, None, None].expand(-1, cm.shape[1], -1)],
            dim=-1,
        )
        result = self.output(readout)
        valid_output = cm & hm.any(1)[:, None]
        result = result.masked_fill(~valid_output[..., None], 0)
        if self.collect_diagnostics:
            self._summarize(
                weights, mass, semantic, behavior, valid_pairs, valid_output
            )
        return result

    @torch.no_grad()
    def _summarize(self, weights, mass, semantic, behavior, valid_pairs, valid_output):
        pairs = valid_pairs.expand_as(weights)
        if not pairs.any():
            self.stats = {"valid_pairs": weights.new_tensor(0)}
            return
        gates = weights[pairs]
        outputs = valid_output[:, None].expand_as(mass)
        self.stats = {
            "valid_pairs": pairs.sum(),
            "gate_mean": gates.mean(),
            "gate_near_zero_fraction": (gates < 0.01).float().mean(),
            "gate_near_one_fraction": (gates > 0.99).float().mean(),
            "activation_mass_mean": mass[outputs].mean(),
            "semantic_logit_std": semantic[pairs].std(unbiased=False),
            "metadata_logit_std": behavior[pairs].std(unbiased=False),
            "raw_similarity_weight_mean": self.raw_similarity_weight.mean().detach(),
        }
