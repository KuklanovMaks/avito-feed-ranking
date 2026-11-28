"""Fresh matched models; architecture-specific constructors cannot shift shared weights."""

import hashlib
from dataclasses import replace

import torch

from .knots import knots_digest
from .model import FeedRanker


def _state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def build_fresh_model(config, knots, seed=42):
    """Return (model, audit), without loading any trained checkpoint.

    The fresh control is the reference for every unchanged module. The compact
    arm has a new head and context stream; those use a separate fixed CPU seed.
    CPU dropout starts at the same post-reference RNG state for every arm.
    CUDA/data-loader seeds remain the caller's responsibility.
    """
    with torch.random.fork_rng(devices=[]):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        torch.set_rng_state(generator.get_state())
        reference = FeedRanker(knots, replace(config, routing_mode="control"))
        reference_rng = torch.get_rng_state()
        reference_state = reference.state_dict()

        if config.routing_mode == "control":
            model = reference
            common = reference_state
        else:
            generator.manual_seed(seed + 1009)
            torch.set_rng_state(generator.get_state())
            model = FeedRanker(knots, config)
            target = model.state_dict()
            replaced = (
                ("head.", "candidate_encoder.") if config.routing_mode == "late_compact" else ()
            )
            common = {
                name: value
                for name, value in reference_state.items()
                if not name.startswith(replaced)
            }
            if any(
                name not in target or target[name].shape != value.shape
                for name, value in common.items()
            ):
                raise ValueError("Shared routing modules changed shape or disappeared.")
            model.load_state_dict({**target, **common}, strict=True)
            if any(
                not torch.equal(model.state_dict()[name], value) for name, value in common.items()
            ):
                raise ValueError("Fresh shared tensors did not transfer exactly.")

        audit = {
            "kind": "fresh_matched_routing_reference",
            "seed": seed,
            "new_modules_seed": seed + 1009,
            "routing_mode": config.routing_mode,
            "torch_version": str(torch.__version__),
            "knots_digest": knots_digest(knots),
            "reference_state_sha256": _state_digest(reference_state),
            "shared_state_sha256": _state_digest(common),
            "shared_tensors": len(common),
            "shared_tensors_equal": True,
            "new_or_replaced_tensors": sorted(set(model.state_dict()) - set(common)),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "trained_weights_loaded": False,
        }
    torch.set_rng_state(reference_rng)
    return model, audit
