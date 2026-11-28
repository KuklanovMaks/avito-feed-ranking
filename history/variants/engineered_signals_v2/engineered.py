"""Fixed within-feed geometry and score-preserving mature checkpoint transfer.

This module only imports leaf feature/config modules. In particular, knots is
imported inside the transfer function, after package initialization is complete.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

from .cb_features import FEATURE_NAMES as CB_NAMES
from .cb_features import cb_extra_features
from .config import ModelConfig
from .context_features import FEATURE_NAMES as CONTEXT_NAMES
from .context_features import from_prepared_batch
from .history_features import FEATURE_NAMES as HISTORY_NAMES
from .history_features import history_candidate_features_torch

FEATURE_SCHEMA = "avito-engineered-history18-context20-availability20-metadata46-v2"
FEATURE_NAMES = (
    *("history/" + name for name in HISTORY_NAMES),
    *("context/" + name for name in CONTEXT_NAMES),
    *("context_available/" + name for name in CONTEXT_NAMES),
    *("metadata/" + name for name in CB_NAMES),
)
FEATURE_COUNT = len(FEATURE_NAMES)
FEATURE_SOURCE_SHA256 = {
    "cb_features.py": "ebde86e4bffd7df977c9ec266d049fcb4f1c2c317f41162d64c52669ac97de13",
    "history_features.py": "ec9e973f08c05d4c7a7116743a96df1417f05323b7748ee3c33e4e9c60dac136",
    "context_features.py": "388a466e6723cef9dc3d5537f04f8c4d2d32a0bf3e40b1b469423e89d4c08fdb",
}
V6_SOURCE_SHA256 = "7f431933414ba48b6efd515cec6b328a9ace730e3459856f00e1efb81214b007"
V6_CHECKPOINT_SHA256 = (
    "de6370cf6ebd1864e9b4c861beacbfe1ac34acc15e35610450688f2eab2e791e"
)
NP_SOURCE_SHA256 = "e2429ece1b0577f3ae7fd46094f4bad7ca7133aa3814c8f26456841ac097b92d"
NEW_PARAMETERS = ("numeric.engineered_deep.weight", "numeric.engineered_fusion.weight")
NP_PARAMETERS = (
    "numeric.target_prior_deep.weight",
    "numeric.target_prior_fusion.weight",
)
FAMILY_MASKS = {
    "history": (1.0,) * 18 + (0.0,) * 86,
    "context": (0.0,) * 18 + (1.0,) * 40 + (0.0,) * 46,
    "metadata": (0.0,) * 58 + (1.0,) * 46,
    "joint": (1.0,) * FEATURE_COUNT,
}


@torch.no_grad()
def prepare_engineered(batch):
    """Compute all modes' common fixed inputs after the original prepared tensors.

    Geometry runs on the input device (GPU in training), outside autocast and
    autograd. Context availability is retained as 20 explicit FP32 coordinates.
    No target, item-ID prior, original candidate position or parent score enters
    these features. History geometry does retain original ordinal event ages.
    """
    with torch.autocast(device_type=batch["candidate_mask"].device.type, enabled=False):
        history = history_candidate_features_torch(batch, candidate_chunk=32)
        context = from_prepared_batch(batch, query_chunk=64)
        metadata = cb_extra_features(batch)
        values = torch.cat(
            [history, context.values, context.available.float(), metadata], dim=-1
        )
        return values.masked_fill(~batch["candidate_mask"][..., None], 0)


def masked_engineered(batch, mask, mode, reference):
    """Mask a whole family, including its availability flags, before projection."""
    if mode == "none":
        return reference.new_zeros((reference.shape[0], FEATURE_COUNT))
    if mode not in FAMILY_MASKS:
        raise ValueError("Unknown engineered-feature mode")
    if batch.get("engineered_feature_schema") != FEATURE_SCHEMA:
        raise ValueError(
            "Enabled engineered features require the fixed prepared schema"
        )
    values = batch["engineered_features"][mask].detach().float()
    if values.shape != (reference.shape[0], FEATURE_COUNT):
        raise ValueError(
            "Engineered features must have 104 aligned candidate coordinates"
        )
    return values * values.new_tensor(FAMILY_MASKS[mode])


@dataclass(frozen=True)
class LoadedParent:
    """In-process verified payload; checkpoints still store ordinary dictionaries."""

    payload: dict
    sha256: str


def read_mature_parent(path, expected_sha256):
    """Read one trusted immutable checkpoint through its externally pinned SHA.

    The caller chooses an actual completed endpoint after the current experiment;
    this source does not guess or automatically select an endpoint.
    """
    if len(expected_sha256) != 64 or any(
        c not in "0123456789abcdef" for c in expected_sha256
    ):
        raise ValueError("Expected a nonempty lowercase checkpoint SHA256")
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
        if digest.hexdigest() != expected_sha256:
            raise ValueError("Mature parent checkpoint differs from its selected SHA")
        stream.seek(0)
        parent = torch.load(stream, map_location="cpu", weights_only=False)
    source = parent["metadata"]["source_digest"]
    if source == V6_SOURCE_SHA256:
        if expected_sha256 != V6_CHECKPOINT_SHA256 or parent.get("inference_only"):
            raise ValueError("Only the pinned development V6 LAST is accepted")
    elif source == NP_SOURCE_SHA256:
        recipe = parent["metadata"].get("recipe", {}).get("settings", {})
        if (
            parent.get("inference_only") is not True
            or recipe.get("schema") != "neural-target-prior-pair-v2"
            or recipe.get("source_sha256") != NP_SOURCE_SHA256
            or recipe.get("parent_sha256") != V6_CHECKPOINT_SHA256
            or parent.get("mode")
            != parent["metadata"]["model"].get("target_prior_mode")
        ):
            raise ValueError("Expected an explicitly selected NP-v2 fixed endpoint")
    else:
        raise ValueError("Mature parent must be original V6 or the frozen NP-v2 source")
    parent.pop("optimizer", None)
    return LoadedParent(parent, expected_sha256)


def load_engineered_parent_weights(model, loaded, knots):
    """Preserve every existing tensor, including learned NP weights and mode."""
    from .knots import knots_digest

    if not isinstance(loaded, LoadedParent):
        raise TypeError("Load the pinned parent with read_mature_parent first")
    parent, metadata = loaded.payload, loaded.payload["metadata"]
    source = metadata["source_digest"]
    if source not in (V6_SOURCE_SHA256, NP_SOURCE_SHA256):
        raise ValueError("Unrecognized parent source")
    if source == V6_SOURCE_SHA256 and loaded.sha256 != V6_CHECKPOINT_SHA256:
        raise ValueError("Original V6 parent differs from the pinned LAST")
    actual = ModelConfig(**metadata["model"])
    expected = replace(model.config, engineered_mode="none")
    if json.dumps(asdict(actual), sort_keys=True) != json.dumps(
        asdict(expected), sort_keys=True
    ):
        raise ValueError(
            "Parent configuration differs beyond engineered_mode; preserve NP mode"
        )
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
        raise ValueError("Require the mature V6-shaped H0C4 architecture")
    if str(metadata["torch_version"]) != str(torch.__version__):
        raise ValueError("Parent Torch version differs from the runtime")
    if (
        knots_digest(knots) != metadata["knots_digest"]
        or knots_digest(parent["knots"]) != metadata["knots_digest"]
    ):
        raise ValueError("PLE knots must be identical to the selected parent")
    if source == V6_SOURCE_SHA256 and actual.target_prior_mode != "none":
        raise ValueError("Original V6 cannot carry a learned target-prior mode")
    if actual.target_prior_mode != "none" and not metadata.get(
        "target_prior_index_sha256"
    ):
        raise ValueError("An active NP parent must retain its index provenance")
    original, targets = parent["model"], model.state_dict()
    new_names = set(NEW_PARAMETERS)
    if source == V6_SOURCE_SHA256:
        new_names.update(NP_PARAMETERS)
    if set(targets) - set(original) != new_names or set(original) - set(targets):
        raise ValueError("Unexpected parent/state keys beyond the new side projections")
    mapped = {}
    for name, target in targets.items():
        if name in new_names:
            mapped[name] = torch.zeros_like(target)
        else:
            if (
                original[name].shape != target.shape
                or original[name].dtype != target.dtype
            ):
                raise ValueError(
                    f"Existing parent tensor changed shape or dtype: {name}"
                )
            mapped[name] = original[name]
    model.load_state_dict(mapped, strict=True)
    for name, value in model.state_dict().items():
        if name in original and not torch.equal(value.cpu(), original[name].cpu()):
            raise ValueError(
                f"Existing parent tensor was not preserved exactly: {name}"
            )
        if name in new_names and torch.count_nonzero(value):
            raise ValueError(f"New side projection is not zero: {name}")
    return {
        "parent_sha256": loaded.sha256,
        "parent_source_digest": source,
        "target_prior_mode": actual.target_prior_mode,
        "engineered_mode": model.config.engineered_mode,
        "old_tensors_exact": True,
        "new_parameters": sorted(new_names),
        "new_parameter_count": sum(targets[name].numel() for name in new_names),
        "engineered_parameter_count": sum(
            targets[name].numel() for name in NEW_PARAMETERS
        ),
        "optimizer_loaded": False,
        "rng_restored": False,
    }
