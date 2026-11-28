"""Exact fresh common initialization shared with the gated control."""

import hashlib
import json
from pathlib import Path


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_common_initialization(model, knots, initial_state: Path):
    """Load only fresh A common tensors, verify provenance, restore post-A CPU RNG."""
    initial_state = Path(initial_state)
    import torch

    from .knots import knots_digest

    payload = torch.load(initial_state, map_location="cpu", weights_only=False)
    reference = json.loads(
        initial_state.with_suffix(".reference.json").read_text(encoding="utf-8")
    )
    if (
        payload.get("kind") != "fresh_seeded_reference_A"
        or payload["reference"] != reference
    ):
        raise ValueError("Initial state is not the recorded fresh A initialization")
    if reference["knots_digest"] != knots_digest(knots):
        raise ValueError("Initial state PLE knots differ")
    if reference["torch_version"] != str(torch.__version__):
        raise ValueError("Initial state PyTorch version differs")
    if reference["training"]["seed"] != 42:
        raise ValueError("Reference A and the direct-history recipe must use seed 42")
    expected = dict(reference["model"])
    expected.pop("gate_input")
    expected.pop("history_branch_rms_norm")
    reference_depth = expected["history_layers"]
    expected["history_layers"] = 0
    if json.dumps(expected, sort_keys=True) != json.dumps(
        model.configuration(), sort_keys=True
    ):
        raise ValueError(
            "Reference and direct-history model common architecture differs"
        )
    state = payload["state"]
    history_suffixes = (
        "norm_attention.weight",
        "norm_attention.bias",
        "norm_ffn.weight",
        "norm_ffn.bias",
        "attention.qkv.weight",
        "attention.qkv.bias",
        "attention.output.weight",
        "attention.output.bias",
        "ffn.up.weight",
        "ffn.value.weight",
        "ffn.down.weight",
        "gate_attention.weight",
        "gate_attention.bias",
        "gate_ffn.weight",
        "gate_ffn.bias",
    )
    expected_removed = {
        f"history_encoder.blocks.{i}.{suffix}"
        for i in range(reference_depth)
        for suffix in history_suffixes
    }
    expected_removed.update(
        f"candidate_encoder.blocks.{i}.{gate}.{field}"
        for i in range(model.config.candidate_layers)
        for gate in ("gate_attention", "gate_ffn")
        for field in ("weight", "bias")
    )
    removed = {
        key
        for key in state
        if key.startswith("history_encoder.blocks.")
        or ".gate_attention." in key
        or ".gate_ffn." in key
    }
    if removed != expected_removed:
        raise ValueError(
            "Reference history/gate tensors differ from expected exclusions"
        )
    common = {key: value for key, value in state.items() if key not in expected_removed}
    model.load_state_dict(common, strict=True)
    if not all(
        torch.equal(value, common[key]) for key, value in model.state_dict().items()
    ):
        raise ValueError("Common initial tensors did not transfer exactly")
    torch.set_rng_state(payload["cpu_rng"])
    return {
        "kind": payload["kind"],
        "initial_sha256": file_digest(initial_state),
        "reference_source_digest": reference["source_digest"],
        "reference_seed": reference["training"]["seed"],
        "removed_history_and_gate_tensors": len(removed),
        "reference_history_layers": reference_depth,
        "common_tensors_equal": True,
    }
