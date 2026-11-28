"""Feature-specific numeric/semantic fields with explicit pairwise interactions."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .layers import mlp
from .numeric import NumericEncoder


class FieldProjection(nn.Module):
    """Independent affine maps for fields; one batched operation, no field mixing."""

    def __init__(self, fields, input_width, output_width=32):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(fields, input_width, output_width))
        self.bias = nn.Parameter(torch.empty(fields, output_width))
        bound = 1 / math.sqrt(input_width)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, values):
        return F.silu(torch.einsum("nfi,fio->nfo", values, self.weight) + self.bias)


class FieldNumericEncoder(NumericEncoder):
    """29 named fields -> 406 pair products -> a shared 256-wide numeric output.

    Original PLE, metadata summaries and x0 remain available under their old names.
    The replacement changes interaction learning, not the supplied information.
    """

    def __init__(self, config, knots):
        super().__init__(config, knots)
        if config.ple_width != 16 or not config.event_summary:
            raise ValueError("This field experiment requires PLE16 and event_summary=True.")
        del self.cross, self.deep, self.fusion
        self.numeric_fields = FieldProjection(23, 18)
        self.metadata_fields = FieldProjection(2, 32)
        self.semantic_fields = FieldProjection(4, 128)
        pairs = torch.triu_indices(29, 29, offset=1)
        self.register_buffer("pair_left", pairs[0])
        self.register_buffer("pair_right", pairs[1])
        self.field_mlp = mlp([1341, config.numeric_hidden, config.numeric_width], config.dropout)

    def forward(self, batch, category, return_inputs=False):
        # Preserve PLE boundaries, raw values and multiplicative interactions in FP32.
        with torch.autocast(device_type=category.device.type, enabled=False):
            return self._forward_float(batch, category.float(), return_inputs)

    def _forward_float(self, batch, category, return_inputs):
        mask = batch["candidate_mask"]
        owners = mask.nonzero(as_tuple=True)[0]
        candidate = batch["candidate_numeric"][mask].float()
        shared = batch["shared_numeric"].float()
        available = batch["candidate_available"][mask]
        if self.drop_f4:
            candidate[:, (3, 8)] = 0
            available = available.clone()
            available[:, (3, 8)] = False

        ce = self.candidate_ple(candidate[:, :16], available)
        se = self.shared_ple(shared[:, :7], batch["shared_available"])[owners]
        summary = self.category_event_summary(
            batch, owners, batch["candidate_category"][mask].long()
        )
        numeric_embeddings = torch.cat([ce, se], dim=-1).reshape(-1, 23, 16)
        values = torch.cat([candidate[:, :16], shared[owners, :7]], dim=-1)
        availability = torch.cat([available, batch["shared_available"][owners]], dim=-1)
        numeric = self.numeric_fields(
            torch.cat([numeric_embeddings, values[..., None], availability[..., None]], dim=-1)
        )
        metadata = self.metadata_fields(torch.stack([category[mask], summary], dim=1))

        user = batch["user_vector"][owners].float()
        item = batch["candidate_vector"][mask].float()
        views = torch.stack([user, item, user * item, (user - item).abs()], dim=1)
        user_valid = batch["user_valid"][owners]
        item_valid = batch["candidate_valid"][mask]
        joint_valid = batch["pair_valid"][mask]
        semantic_valid = torch.stack([user_valid, item_valid, joint_valid, joint_valid], dim=1)
        semantic = self.semantic_fields(views).masked_fill(~semantic_valid[..., None], 0)

        fields = torch.cat([numeric, metadata, semantic], dim=1)
        gram = torch.bmm(fields, fields.transpose(1, 2)) / math.sqrt(32)
        interactions = gram[:, self.pair_left, self.pair_right]
        # seen/category, candidate-vector and item-ID flags; user flags and daily phase.
        flags = torch.cat([candidate[:, 16:19], shared[owners, 7:11]], dim=-1)
        encoded = self.field_mlp(torch.cat([fields.flatten(1), interactions, flags], dim=-1))
        output = encoded.new_zeros((*mask.shape, encoded.shape[-1]))
        output[mask] = encoded

        # Exactly the original x0[462], including differentiable learned embeddings.
        x0 = torch.cat([ce, se, candidate, shared[owners], category[mask], summary], dim=-1)
        if self.collect_diagnostics:
            with torch.no_grad():
                self.stats = {
                    "input_rms": x0.square().mean().sqrt(),
                    "field_rms": fields.square().mean().sqrt(),
                    "interaction_rms": interactions.square().mean().sqrt(),
                    "output_rms": encoded.square().mean().sqrt(),
                }
        if return_inputs:
            inputs = x0.new_zeros((*mask.shape, x0.shape[-1]))
            inputs[mask] = x0
            return output, inputs
        return output
