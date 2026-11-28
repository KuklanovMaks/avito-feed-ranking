"""Shared fresh A initialization with explicit zero-padded feature expansions."""

import hashlib
import json
from pathlib import Path


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def expanded_tensor(key, old, target, config):
    """All added connections start at zero; old coordinates retain their weights."""
    import torch

    new = torch.zeros_like(target)
    width = 23 * config.ple_width + 30 + 32
    if key == "head.0.weight" and config.local_skip:
        d = config.width
        new[:, :d] = old[:, :d]
        new[:, 2 * d :] = old[:, d:]
    elif config.event_summary and key in (
        "numeric.cross.0.weight",
        "numeric.cross.1.weight",
    ):
        new[:width, :width] = old
    elif config.event_summary and key in (
        "numeric.cross.0.bias",
        "numeric.cross.1.bias",
    ):
        new[:width] = old
    elif key == "event_mlp.0.weight" and config.vector_norms:
        new[:, :195] = old
    elif key == "numeric.deep.0.weight":
        new[:, :width] = old
    elif key == "numeric.fusion.weight":
        new[:, :width] = old[:, :width]
        cross_width = width + (32 if config.event_summary else 0)
        new[:, cross_width : cross_width + config.numeric_width] = old[:, width:]
    else:
        raise ValueError(f"Unexpected changed tensor shape: {key}")
    return new


def load_common_initialization(model, knots, initial_state: Path):
    import torch

    from .knots import knots_digest

    initial_state = Path(initial_state)
    payload = torch.load(initial_state, map_location="cpu", weights_only=False)
    reference = json.loads(
        initial_state.with_suffix(".reference.json").read_text(encoding="utf-8")
    )
    if (
        payload.get("kind") != "fresh_seeded_reference_A"
        or payload["reference"] != reference
    ):
        raise ValueError("Not the recorded fresh A initialization")
    if reference["knots_digest"] != knots_digest(knots):
        raise ValueError("Initial state PLE knots differ")
    if (
        reference["torch_version"] != str(torch.__version__)
        or reference["training"]["seed"] != 42
    ):
        raise ValueError("Initial state PyTorch version or seed differs")
    expected, actual = dict(reference["model"]), model.configuration()
    reference_h, reference_c = expected["history_layers"], expected["candidate_layers"]
    expected.pop("gate_input")
    expected.pop("history_branch_rms_norm")
    if (
        actual["history_layers"] not in (0, reference_h)
        or not 0 < actual["candidate_layers"] <= reference_c
    ):
        raise ValueError("Unsupported history/candidate depth relative to fresh A")
    for key in (
        "history_layers",
        "candidate_layers",
        "local_skip",
        "event_summary",
        "drop_f4",
        "vector_norms",
        "exposure_features",
        "recent_category",
        "target_prior_mode",
    ):
        expected[key] = actual[key]
    if json.dumps(expected, sort_keys=True) != json.dumps(actual, sort_keys=True):
        raise ValueError("Common architecture differs from reference A")

    state, targets = payload["state"], model.state_dict()
    suffixes = (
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
    )
    gates = tuple(
        f"{gate}.{field}"
        for gate in ("gate_attention", "gate_ffn")
        for field in ("weight", "bias")
    )
    excluded = set()
    for encoder, depth, retained in (
        ("history_encoder", reference_h, actual["history_layers"]),
        ("candidate_encoder", reference_c, actual["candidate_layers"]),
    ):
        for i in range(depth):
            excluded.update(f"{encoder}.blocks.{i}.{suffix}" for suffix in gates)
            if i >= retained:
                excluded.update(f"{encoder}.blocks.{i}.{suffix}" for suffix in suffixes)
    if set(state) - set(targets) != excluded:
        raise ValueError(
            "Removed reference tensors differ from exact expected exclusions"
        )
    additions = (
        {"numeric.summary_type.weight", "numeric.summary_source.weight"}
        if actual["event_summary"]
        else set()
    )
    projections = {
        "numeric.target_prior_deep.weight",
        "numeric.target_prior_fusion.weight",
    }
    additions |= projections
    if set(targets) - set(state) != additions:
        raise ValueError("Unexpected new parameter/buffer keys")
    generator = torch.Generator(device="cpu").manual_seed(reference["training"]["seed"])
    new_values = {
        key: (
            torch.zeros_like(targets[key], device="cpu")
            if key in projections
            else torch.empty_like(targets[key], device="cpu").normal_(
                std=0.02, generator=generator
            )
        )
        for key in sorted(additions)
    }
    new_digest = hashlib.sha256()
    for key, value in new_values.items():
        new_digest.update(key.encode())
        new_digest.update(value.numpy().tobytes())
    mapped, expanded = {}, []
    for key, target in targets.items():
        if key in additions:
            mapped[key] = new_values[key]
        elif target.shape == state[key].shape:
            mapped[key] = state[key]
        else:
            mapped[key] = expanded_tensor(key, state[key], target, model.config)
            expanded.append(key)
    model.load_state_dict(mapped, strict=True)
    if not all(
        torch.equal(value, mapped[key]) for key, value in model.state_dict().items()
    ):
        raise ValueError("Mapped initial tensors did not transfer exactly")
    torch.set_rng_state(payload["cpu_rng"])
    return {
        "kind": payload["kind"],
        "initial_sha256": file_digest(initial_state),
        "reference_source_digest": reference["source_digest"],
        "reference_seed": 42,
        "removed_tensors": len(excluded),
        "expanded_tensors": expanded,
        "new_tensors": sorted(additions),
        "new_tensors_sha256": new_digest.hexdigest() if additions else None,
        "common_tensors_equal": True,
        "feature_flags": {
            key: actual[key]
            for key in (
                "local_skip",
                "event_summary",
                "drop_f4",
                "vector_norms",
                "exposure_features",
                "recent_category",
            )
        },
    }
