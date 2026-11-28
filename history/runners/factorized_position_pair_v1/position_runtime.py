"""Three train-only offsets around unchanged relevance scores and ordinary CE."""

import hashlib
import json
from contextlib import contextmanager

import torch

from avito_ranker.objectives import feed_losses

BIAS_NAME = "position_bias"


def named_optimizer_state(model, optimizer, exclude_bias=False):
    """Bind every existing moment to its parameter name, never just its array slot."""
    names = {id(p): name for name, p in model.named_parameters()}
    groups, states = [], {}
    for group in optimizer.param_groups:
        parameters = [
            p
            for p in group["params"]
            if not (exclude_bias and names[id(p)] == BIAS_NAME)
        ]
        if not parameters:
            continue
        settings = {key: value for key, value in group.items() if key != "params"}
        groups.append(
            {"names": [names[id(p)] for p in parameters], "settings": settings}
        )
        for parameter in parameters:
            digest = hashlib.sha256()
            for key, value in sorted(optimizer.state.get(parameter, {}).items()):
                digest.update(key.encode())
                if torch.is_tensor(value):
                    value = value.detach().cpu().contiguous()
                    digest.update(str((value.dtype, tuple(value.shape))).encode())
                    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
                else:
                    digest.update(json.dumps(value, sort_keys=True).encode())
            states[names[id(parameter)]] = digest.hexdigest()
    return {"groups": groups, "state_sha256_by_name": states}


def attach_position(model, optimizer):
    if hasattr(model, BIAS_NAME) or len(optimizer.param_groups) != 2:
        raise ValueError(
            "Position attachment requires the restored original two-group optimizer."
        )
    before = named_optimizer_state(model, optimizer)
    parameter = torch.nn.Parameter(
        torch.zeros(3, device=next(model.parameters()).device)
    )
    model.register_parameter(BIAS_NAME, parameter)
    optimizer.add_param_group(
        {
            "params": [parameter],
            "weight_decay": 0.0,
            "lr": 10 * optimizer.param_groups[0]["lr"],
        }
    )
    after = named_optimizer_state(model, optimizer, exclude_bias=True)
    if before != after:
        raise ValueError(
            "Attaching position offsets changed an original named AdamW state/group."
        )
    return {
        "original_named_optimizer": before,
        "new_parameter": BIAS_NAME,
        "shape": [3],
        "new_group": 2,
        "weight_decay": 0.0,
        "lr_multiplier": 10.0,
        "new_state": "empty until first available gradient tensor",
        "original_state_unchanged": True,
    }


def offsets_for(position, bias, mask):
    if position.shape != mask.shape or bias.shape != (3,):
        raise ValueError("Position/bias shape differs from the candidate layout.")
    bucket = (position >= 5).long() + (position >= 20).long() + (position >= 50).long()
    values = torch.cat([bias.new_zeros(1), bias])
    return values[bucket].masked_fill(~mask, 0)


@contextmanager
def position_runtime(model, optimizer, arm):
    """Hooks are inert for nested validation; every handle is removed in finally."""
    if arm not in ("ce", "position_ce") or not hasattr(model, BIAS_NAME):
        raise ValueError("Unknown arm or missing migrated bias.")
    if (
        len(optimizer.param_groups) != 3
        or len(optimizer.param_groups[2]["params"]) != 1
        or optimizer.param_groups[2]["params"][0] is not model.position_bias
    ):
        raise ValueError("The extra optimizer group is not exactly the three offsets.")

    def score_hook(module, args, kwargs, output):
        if not module.training:
            return output
        batch = args[0] if args else kwargs["batch"]
        scores, taps = output if isinstance(output, tuple) else (output, None)
        composite = scores
        if arm == "position_ce":
            offset = offsets_for(
                batch["observed_pos"], module.position_bias, batch["candidate_mask"]
            )
            with torch.autocast(device_type=scores.device.type, enabled=False):
                composite = scores.float() + offset.float()
        if getattr(module, "collect_diagnostics", False):
            with torch.no_grad():
                module.stats.update(
                    relevance_ce_on_diagnostic_microbatch=feed_losses(
                        scores, batch["target"], batch["candidate_mask"]
                    ).mean(),
                    composite_ce_on_diagnostic_microbatch=feed_losses(
                        composite, batch["target"], batch["candidate_mask"]
                    ).mean(),
                )
        if arm == "ce":
            return output
        return (composite, taps) if taps is not None else composite

    def before_step(current_optimizer, _args, _kwargs):
        groups = current_optimizer.param_groups
        if groups[2]["weight_decay"] != 0 or groups[0]["lr"] != groups[1]["lr"]:
            raise ValueError(
                "Original base LR groups or position weight decay changed."
            )
        groups[2]["lr"] = 10 * groups[0]["lr"]

    forward_handle = model.register_forward_hook(score_hook, with_kwargs=True)
    step_handle = optimizer.register_step_pre_hook(before_step)
    try:
        yield
    finally:
        step_handle.remove()
        forward_handle.remove()


class PositionLogger:
    def __init__(self, logger, model, optimizer, arm):
        self.logger, self.model, self.optimizer, self.arm = (
            logger,
            model,
            optimizer,
            arm,
        )

    def __getattr__(self, name):
        return getattr(self.logger, name)

    def scalars(self, values, step):
        values = dict(values)
        if "train/loss" in values:
            name = "composite_ce" if self.arm == "position_ce" else "ce"
            values[f"train/{name}"] = values.pop("train/loss")
            values["optimizer/position_lr"] = self.optimizer.param_groups[2]["lr"]
            values.update(
                {
                    f"position/offset_{name}": value
                    for name, value in zip(
                        ("5_19", "20_49", "50_plus"), self.model.position_bias.detach()
                    )
                }
            )
        self.logger.scalars(values, step)
