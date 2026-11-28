"""Two rounds of typed slots, shared history and permutation-equivariant context."""

import math

import torch
from torch import nn
from torch.nn import functional as F

WIDTH, HEADS, SLOTS = 128, 4, 4
SLOT_INPUTS = (654, 518, 67, 775)


def masked(values, mask):
    return values.masked_fill(~mask[..., None], 0)


class SharedMemoryAttention(nn.Module):
    """K/V stay B×heads×H×head_width even for 4M candidate queries."""

    def __init__(self, dropout):
        super().__init__()
        self.query = nn.Linear(WIDTH, WIDTH, bias=False)
        self.key = nn.Linear(WIDTH, WIDTH, bias=False)
        self.value = nn.Linear(WIDTH, WIDTH, bias=False)
        self.output = nn.Linear(WIDTH, WIDTH, bias=False)
        self.dropout = dropout

    @staticmethod
    def heads(values):
        return values.reshape(values.shape[0], -1, HEADS, WIDTH // HEADS).transpose(
            1, 2
        )

    def forward(self, query, memory, query_mask, memory_mask):
        query = self.heads(self.query(masked(query, query_mask)))
        key = self.heads(self.key(masked(memory, memory_mask)))
        value = self.heads(self.value(masked(memory, memory_mask)))
        # One zero sentinel handles empty histories/feeds without all-masked rows.
        # It is excluded whenever a real key exists and adds no learned signal.
        sentinel = key.new_zeros((key.shape[0], HEADS, 1, WIDTH // HEADS))
        key, value = (torch.cat([x, sentinel], dim=2) for x in (key, value))
        allowed = torch.cat([memory_mask, ~memory_mask.any(1, keepdim=True)], dim=1)
        attended = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=allowed[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0,
        )
        merged = attended.transpose(1, 2).reshape(*query_mask.shape, WIDTH)
        return masked(self.output(merged), query_mask)


class Block(nn.Module):
    """Separate query/memory normalization; pre-LN residual attention and FFN."""

    def __init__(self, dropout):
        super().__init__()
        self.query_norm = nn.LayerNorm(WIDTH)
        self.memory_norm = nn.LayerNorm(WIDTH)
        self.attention = SharedMemoryAttention(dropout)
        self.ffn_norm = nn.LayerNorm(WIDTH)
        self.ffn = nn.Sequential(
            nn.Linear(WIDTH, 512), nn.SiLU(), nn.Linear(512, WIDTH)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, memory, query_mask, memory_mask):
        query, memory = masked(query, query_mask), masked(memory, memory_mask)
        update = self.attention(
            self.query_norm(query), self.memory_norm(memory), query_mask, memory_mask
        )
        query = masked(query + self.dropout(update), query_mask)
        return masked(query + self.dropout(self.ffn(self.ffn_norm(query))), query_mask)


class Round(nn.Module):
    def __init__(self, dropout):
        super().__init__()
        self.history = Block(dropout)
        self.local = Block(dropout)
        self.cross = Block(dropout)
        self.context = Block(dropout)

    def forward(self, slots, history, candidate_mask, history_mask):
        batch_size, candidates = candidate_mask.shape
        history = self.history(history, history, history_mask, history_mask)
        local = slots.reshape(batch_size * candidates, SLOTS, WIDTH)
        local_mask = candidate_mask.reshape(-1, 1).expand(-1, SLOTS)
        local = self.local(local, local, local_mask, local_mask)
        queries = local.reshape(batch_size, candidates * SLOTS, WIDTH)
        query_mask = (
            candidate_mask[..., None].expand(-1, -1, SLOTS).reshape(batch_size, -1)
        )
        retrieved = self.cross(queries, history, query_mask, history_mask)
        slots = retrieved.reshape(batch_size, candidates, SLOTS, WIDTH)
        summary = slots.mean(2)
        context = self.context(summary, summary, candidate_mask, candidate_mask)
        # No candidate positions or causal candidate order. This feedback changes
        # round two's history queries, while history memory remains shared.
        slots = masked(slots + context[:, :, None], candidate_mask[..., None])
        return slots, history


class TypedHistoryContext(nn.Module):
    """Lossy grouped views augment, rather than replace, the native head inputs."""

    def __init__(self, dropout=0.1):
        super().__init__()
        self.slot_projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(size),
                    nn.Linear(size, WIDTH),
                    nn.SiLU(),
                    nn.LayerNorm(WIDTH),
                )
                for size in SLOT_INPUTS
            ]
        )
        self.category = nn.Embedding(54, 16)
        self.event_type = nn.Embedding(11, 8)
        self.event_source = nn.Embedding(31, 8)
        self.position = nn.Embedding(256, 16)
        for table in (self.category, self.event_type, self.event_source, self.position):
            nn.init.normal_(table.weight, std=0.02)
        self.history_input = nn.Sequential(nn.LayerNorm(180), nn.Linear(180, WIDTH))
        self.rounds = nn.ModuleList([Round(dropout) for _ in range(2)])
        self.output_norm = nn.LayerNorm(WIDTH)

    def history_tokens(self, batch):
        mask = batch["history_mask"]
        position = torch.arange(mask.shape[1], device=mask.device)
        ordinal = position.float().log1p() / math.log1p(256)
        valid = mask & batch["history_valid"]
        scalars = torch.cat(
            [
                valid[..., None].float(),
                batch["history_aux"][..., :1].float(),
                batch["history_aux"][..., 1:2].float() / math.log1p(256),
                ordinal[None, :, None].expand(len(mask), -1, -1),
            ],
            dim=-1,
        )
        fields = torch.cat(
            [
                masked(batch["history_vector"], valid),
                self.category(batch["history_category"].long().masked_fill(~mask, 0)),
                self.event_type(batch["history_type"].long().masked_fill(~mask, 0)),
                self.event_source(batch["history_source"].long().masked_fill(~mask, 0)),
                self.position(position)[None].expand(len(mask), -1, -1),
                scalars,
            ],
            dim=-1,
        )
        return masked(self.history_input(masked(fields, mask)), mask)

    def forward(self, batch, native_head_input):
        cm, hm = batch["candidate_mask"], batch["history_mask"]
        # Exact native layout: local768, raw-H768, numeric256, evidence6,
        # x0[PLE368 + numeric30 + category32 + event-summary32], semantic512.
        _, raw_history, numeric, evidence, x0, geometry = native_head_input.split(
            [768, 768, 256, 6, 462, 512], dim=-1
        )
        flags = torch.stack(
            [
                batch["candidate_category"] > 0,
                batch["candidate_valid"],
                batch["user_valid"][:, None].expand_as(cm),
            ],
            dim=-1,
        ).float()
        length = hm.sum(1).float().log1p() / math.log1p(256)
        inputs = (
            torch.cat([x0[..., :398], numeric], dim=-1),
            torch.cat([geometry, evidence], dim=-1),
            torch.cat([x0[..., 398:], flags], dim=-1),
            torch.cat(
                [
                    raw_history,
                    evidence,
                    length[:, None, None].expand(-1, cm.shape[1], -1),
                ],
                dim=-1,
            ),
        )
        slots = torch.stack(
            [
                masked(project(masked(values, cm)), cm)
                for project, values in zip(self.slot_projections, inputs)
            ],
            dim=2,
        )
        history = self.history_tokens(batch)
        for layer in self.rounds:
            slots, history = layer(slots, history, cm, hm)
        # Mean-four is another lossy readout. All native bypasses remain intact.
        return masked(self.output_norm(slots.mean(2)), cm)
