"""Small whole-history states that adjust queries without rewriting events."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class HistoryIntent(nn.Module):
    """GRU sequence state or a parameter-matched event-MLP mean.

    The supplied 244 fields retain their original ordinal positions and ages.
    GRU traversal alone reverses the real prefix from oldest to newest. Both
    encoders have 59,136 parameters; the zero-initialized query map adds 16,384.
    """

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode == "gru":
            self.encoder = nn.GRU(244, 64, batch_first=True, bias=False)
        elif mode == "mlp_pool":
            self.encoder = nn.Sequential(
                nn.Linear(244, 192, bias=False),
                nn.SiLU(),
                nn.Linear(192, 64, bias=False),
                nn.Tanh(),
            )
        else:
            raise ValueError("Intent mode must be gru or mlp_pool.")
        self.to_queries = nn.Linear(64, 256, bias=False)
        nn.init.zeros_(self.to_queries.weight)

    def forward(self, values, mask):
        # Use one explicit precision policy for the recurrent and pooled controls.
        with torch.autocast(device_type=values.device.type, enabled=False):
            values = values.float()
            lengths = mask.sum(1)
            if self.mode == "mlp_pool":
                events = self.encoder(values.masked_fill(~mask[..., None], 0))
                state = events.masked_fill(~mask[..., None], 0).sum(1)
                state = state / lengths.clamp_min(1)[:, None]
            else:
                state = values.new_zeros(len(values), 64)
                nonempty = lengths > 0
                if nonempty.any():
                    events = values[nonempty]
                    real = mask[nonempty]
                    positions = torch.arange(mask.shape[1], device=mask.device)[None]
                    order = torch.where(
                        real, lengths[nonempty, None] - 1 - positions, positions
                    )
                    events = events.gather(1, order[..., None].expand_as(events))
                    packed = pack_padded_sequence(
                        events,
                        lengths[nonempty].cpu(),
                        batch_first=True,
                        enforce_sorted=False,
                    )
                    _, last = self.encoder(packed)
                    state[nonempty] = last[0].to(state.dtype)
            return self.to_queries(state)
