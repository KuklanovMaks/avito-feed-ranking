"""Preserve the previous compact initialization for every unchanged module."""

from dataclasses import replace

import torch

from .model import FeedRanker
from .routing_initialization import _state_digest
from .routing_initialization import build_fresh_model as build_routing_reference


def build_fresh_model(config, knots, seed=42):
    if config.signal_mode == "factorized_joint":
        return _build_joint(config, knots, seed)
    baseline_config = replace(
        config, routing_mode="late_compact", signal_mode="control"
    )
    reference, routing_audit = build_routing_reference(baseline_config, knots, seed)
    reference_rng = torch.get_rng_state()
    reference_state = reference.state_dict()
    mode = config.signal_mode
    if mode == "control":
        model, common = reference, reference_state
    else:
        with torch.random.fork_rng(devices=[]):
            generator = torch.Generator(device="cpu").manual_seed(seed + 2017)
            torch.set_rng_state(generator.get_state())
            model = FeedRanker(knots, config)
        removed = (
            (
                "event_type.",
                "event_source.",
                "positions.",
                "event_mlp.",
                "history_encoder.",
                "query_norm.",
                "readout.",
            )
            if mode == "factorized_history"
            else ("numeric.cross.", "numeric.deep.", "numeric.fusion.")
        )
        common = {
            name: value
            for name, value in reference_state.items()
            if not name.startswith(removed)
        }
        target = model.state_dict()
        if any(
            name not in target or target[name].shape != value.shape
            for name, value in common.items()
        ):
            raise ValueError("An unchanged module disappeared or changed shape.")
        model.load_state_dict({**target, **common}, strict=True)
        if any(
            not torch.equal(model.state_dict()[name], value)
            for name, value in common.items()
        ):
            raise ValueError("Unchanged parameters did not transfer exactly.")
    audit = {
        "kind": "fresh_matched_compact_signal_replacement",
        "signal_mode": mode,
        "seed": seed,
        "new_modules_seed": seed + 2017,
        "reference_state_sha256": _state_digest(reference_state),
        "shared_state_sha256": _state_digest(common),
        "shared_tensors": len(common),
        "shared_tensors_equal": True,
        "new_or_replaced_tensors": sorted(set(model.state_dict()) - set(common)),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "routing_reference": routing_audit,
        "trained_weights_loaded": False,
    }
    torch.set_rng_state(reference_rng)
    return model, audit


def _build_joint(config, knots, seed):
    """Merge independently initialized parents; constructor order cannot shift branches."""
    reference, reference_audit = build_fresh_model(
        replace(config, signal_mode="control"), knots, seed
    )
    reference_rng = torch.get_rng_state()
    history, history_audit = build_fresh_model(
        replace(config, signal_mode="factorized_history"), knots, seed
    )
    numeric, numeric_audit = build_fresh_model(
        replace(config, signal_mode="field_numeric"), knots, seed
    )
    reference_state = reference.state_dict()
    history_state, numeric_state = history.state_dict(), numeric.state_dict()
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator(device="cpu").manual_seed(seed + 2017)
        torch.set_rng_state(generator.get_state())
        model = FeedRanker(knots, config)

    parts = {"shared": {}, "history": {}, "numeric": {}}
    for name, value in model.state_dict().items():
        if name.startswith("factorized_history."):
            origin, component = history_state, "history"
        elif name in reference_state:
            origin, component = reference_state, "shared"
        elif name.startswith("numeric."):
            origin, component = numeric_state, "numeric"
        else:
            raise ValueError(f"No parent initialization for joint tensor: {name}")
        if name not in origin or origin[name].shape != value.shape:
            raise ValueError(f"Joint parent tensor changed shape: {name}")
        parts[component][name] = origin[name]
    transferred = {
        name: value for part in parts.values() for name, value in part.items()
    }
    model.load_state_dict(transferred, strict=True)
    if any(
        not torch.equal(model.state_dict()[name], value)
        for name, value in transferred.items()
    ):
        raise ValueError("Joint component initialization did not transfer exactly.")
    audit = {
        "kind": "fresh_matched_compact_joint_signal_replacement",
        "signal_mode": "factorized_joint",
        "seed": seed,
        "new_modules_seed": seed + 2017,
        "reference_state_sha256": reference_audit["reference_state_sha256"],
        "shared_state_sha256": _state_digest(parts["shared"]),
        "shared_tensors": len(parts["shared"]),
        "shared_tensors_equal": True,
        "new_or_replaced_tensors": sorted(set(transferred) - set(parts["shared"])),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "routing_reference": reference_audit["routing_reference"],
        "trained_weights_loaded": False,
        "components": {
            name: {"state_sha256": _state_digest(state), "tensors": len(state)}
            for name, state in parts.items()
        },
        "parent_initializations": {
            "factorized_history": history_audit,
            "field_numeric": numeric_audit,
        },
        "initial_score_parity_claim": False,
    }
    torch.set_rng_state(reference_rng)
    return model, audit
