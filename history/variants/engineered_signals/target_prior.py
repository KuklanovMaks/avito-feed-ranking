"""Fixed historical-label inputs and score-preserving side projections.

Earlier feed labels are not timestamped by outcome arrival; this is not a proven
online as-of simulation. PositiveIndex fixes the offline temporal contract.
"""

import json
from dataclasses import asdict, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig

FEATURE_NAMES = (
    "prior_count_log1p",
    "prior_seen",
    "prior_available",
    "prior_positive_log1p",
    "posterior_global_logit_lift",
)
NEW_PARAMETERS = (
    "numeric.target_prior_deep.weight",
    "numeric.target_prior_fusion.weight",
)


class ZeroProjection(nn.Module):
    """Bias-free linear map initialized without consuming the random generator."""

    def __init__(self, before, after):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(after, before))

    def forward(self, values):
        return F.linear(values, self.weight)


def prepare_target_prior(batch, index, mode):
    """One CPU query from original IDs/timestamps; labels are never inspected."""
    mask = batch["candidate_mask"].detach().cpu().numpy()
    result = np.zeros((*mask.shape, 5), dtype=np.float32)
    if index is None:
        return torch.from_numpy(result)
    if mode not in ("train", "val"):
        raise ValueError(
            "Target prior mode must explicitly distinguish train and validation."
        )
    ids = batch["item_id"].detach().cpu().numpy()
    times = batch["timestamp"].detach().cpu().numpy()
    owners = np.nonzero(mask)[0]
    values = index.query(ids[mask], times, owners, mode)
    result[mask] = np.column_stack(
        [
            np.log1p(values["prior_count"]),
            values["prior_count"] > 0,
            values["feed_prior_available"][owners],
            values["features"],
        ]
    )
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite historical-label side inputs")
    return torch.from_numpy(result)


def masked_target_prior(batch, mask, mode, reference):
    if mode != "none" and not batch.get("target_prior_index_sha256"):
        raise ValueError("Enabled target priors require a verified bound index.")
    if "target_prior" not in batch:
        if mode != "none":
            raise ValueError("Enabled target priors require verified prepared inputs.")
        return reference.new_zeros((int(mask.sum()), 5))
    values = batch["target_prior"][mask].float()
    if values.shape[-1] != 5:
        raise ValueError("Target priors must contain the exact five-column schema.")
    if mode == "none":
        return torch.zeros_like(values)
    if mode == "exposure":
        return values * values.new_tensor([1, 1, 1, 0, 0])
    if mode == "outcomes":
        return values
    raise ValueError("Unknown target-prior mode")


def load_parent_weights(model, parent, knots):
    """Copy mature V6 weights exactly; do not restore its optimizer or RNG."""
    from .knots import knots_digest

    metadata = parent["metadata"]
    expected = replace(model.config, target_prior_mode="none")
    actual = ModelConfig(**metadata["model"])
    if json.dumps(asdict(actual), sort_keys=True) != json.dumps(
        asdict(expected), sort_keys=True
    ):
        raise ValueError("Parent architecture differs beyond the target-prior mode")
    if (
        actual.width,
        actual.history_layers,
        actual.candidate_layers,
        actual.numeric_hidden,
        actual.numeric_width,
        actual.local_skip,
        actual.event_summary,
        actual.drop_f4,
    ) != (768, 0, 4, 512, 256, True, True, False):
        raise ValueError(
            "Warm-start requires the fixed mature V6 H0C4 combined architecture"
        )
    if str(metadata["torch_version"]) != str(torch.__version__):
        raise ValueError("Parent PyTorch version differs from runtime")
    if (
        knots_digest(knots) != metadata["knots_digest"]
        or knots_digest(parent["knots"]) != metadata["knots_digest"]
    ):
        raise ValueError("Warm-start PLE knots differ from parent")
    original, targets = parent["model"], model.state_dict()
    if set(targets) - set(original) != set(NEW_PARAMETERS) or set(original) - set(
        targets
    ):
        raise ValueError("State-key changes exceed the two new side projections")
    mapped = {}
    for name, target in targets.items():
        if name in NEW_PARAMETERS:
            mapped[name] = torch.zeros_like(target)
        else:
            if (
                original[name].shape != target.shape
                or original[name].dtype != target.dtype
            ):
                raise ValueError(f"Existing V6 tensor changed shape/dtype: {name}")
            mapped[name] = original[name]
    model.load_state_dict(mapped, strict=True)
    for name, value in model.state_dict().items():
        if name in original and not torch.equal(value.cpu(), original[name].cpu()):
            raise ValueError(f"Existing parent tensor changed: {name}")
        if name in NEW_PARAMETERS and torch.count_nonzero(value):
            raise ValueError(f"New projection is not exactly zero: {name}")
    return {
        "mode": model.config.target_prior_mode,
        "old_tensors_exact": True,
        "new_parameters": list(NEW_PARAMETERS),
        "new_parameter_count": 3840,
        "parameters": sum(p.numel() for p in model.parameters()),
        "parent_source_digest": metadata["source_digest"],
        "optimizer_loaded": False,
        "rng_restored": False,
    }
