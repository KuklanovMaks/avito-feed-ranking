"""CPU research adapter; native raw-history and both scoring routes stay intact."""

import torch
from torch import nn
from torch.nn import functional as F

from avito_ranker import FeedRanker
from avito_ranker.checkpoint import source_digest

from .branch import TypedHistoryContext

NATIVE_SOURCE = "decf81e4b73e52efe21851111f2c8ab0365023ff2705b01a7d561573e3102bdb"


class TypedHistoryContextRanker(FeedRanker):
    """Add a zero 128→512 projection before the native main-head SiLU.

    Active-branch dropout advances training RNG before subsequent native head
    dropout. Zero-output TRAIN parity is neither expected nor claimed.
    """

    def __init__(self, knots, config, *, mode="typed", branch_seed=617):
        if source_digest() != NATIVE_SOURCE:
            raise ValueError("Requires the frozen factorized native source.")
        if mode not in ("none", "typed"):
            raise ValueError("Choose explicit NONE or typed extension.")
        if (
            config.signal_mode != "factorized_history"
            or config.routing_mode != "late_compact"
            or (config.width, config.numeric_width, config.ple_width) != (768, 256, 16)
            or tuple(config.head_hidden) != (512, 256)
            or not config.event_summary
        ):
            raise ValueError("Requires the native2772 main-head layout.")
        super().__init__(knots, config)
        if self.numeric.input_width != 462 or self.head[0].in_features != 2772:
            raise ValueError("Native feature layout differs from the reviewed slices.")
        # Initialize on CPU, then move the whole model normally. Do not advance
        # the native CPU RNG stream or initialize/access a CUDA device here.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(branch_seed)
            self.typed_branch = TypedHistoryContext(config.dropout)
        self.typed_output = nn.Parameter(torch.zeros(512, 128, dtype=torch.float32))
        self.typed_mode = mode
        self._typed_inside = False

    def forward(self, batch, return_taps=False):
        if self._typed_inside:
            raise RuntimeError("Reentrant/concurrent typed forward is unsupported.")
        if self.typed_mode == "none":
            return super().forward(batch, return_taps=return_taps)
        device = batch["candidate_mask"].device.type
        amp, dtype = torch.is_autocast_enabled(device), torch.get_autocast_dtype(device)
        calls = 0

        def add_branch(module, inputs, output):
            nonlocal calls
            calls += 1
            if calls != 1 or inputs[0].shape[-1] != 2772 or output.shape[-1] != 512:
                raise RuntimeError("Native head contract changed.")
            # Native head runs FP32; explicitly restore the caller's branch AMP.
            with torch.autocast(device_type=device, enabled=amp, dtype=dtype):
                branch = self.typed_branch(batch, inputs[0])
            with torch.autocast(device_type=device, enabled=False):
                delta = F.linear(branch.float(), self.typed_output)
            return output + delta.masked_fill(~batch["candidate_mask"][..., None], 0)

        self._typed_inside = True
        handle = self.head[0].register_forward_hook(add_branch)
        try:
            result = super().forward(batch, return_taps=return_taps)
            if calls != 1:
                raise RuntimeError("Native head was not called exactly once.")
            return result
        finally:
            handle.remove()
            self._typed_inside = False
