"""Preserve the previous compact initialization for every unchanged module."""

from dataclasses import replace

import torch

from .model import FeedRanker
from .routing_initialization import _state_digest
from .routing_initialization import build_fresh_model as build_routing_reference


def build_fresh_model(config, knots, seed=42):
    baseline_config = replace(
        config, routing_mode="late_compact", signal_mode="control", history_intent="none"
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
        "history_intent": config.history_intent,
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
