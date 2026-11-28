"""Explicit mono diagnostics; no modification of native module globals."""

from collections import defaultdict

import torch

from avito_ranker.monitoring import RunLogger as NativeRunLogger
from avito_ranker.monitoring import activation_statistics, parameter_snapshot


def parameter_group(name):
    parts = name.split(".")
    if len(parts) > 3 and parts[1] == "blocks":
        return ".".join(parts[:4])
    if parts[0] == "numeric" and len(parts) > 1:
        return ".".join(parts[:3] if parts[1] == "cross" else parts[:2])
    return parts[0]


class RunLogger(NativeRunLogger):
    def scalars(self, values, step):
        super().scalars(values, step)
        if "train/loss" in values:
            print(
                f"[train] step={step} epoch={float(values['train/data_epochs']):.4f} "
                f"loss={float(values['train/loss']):.6f} "
                f"lr={float(values['optimizer/learning_rate']):.8g} "
                f"feeds/s={float(values['system/feeds_per_second']):.2f}",
                flush=True,
            )
        if "validation/ndcg" in values:
            print(
                f"[validation] step={step} full_ndcg={float(values['validation/ndcg']):.9f} "
                f"ndcg10={float(values['validation/ndcg_at_10']):.9f} "
                f"loss={float(values['validation/loss']):.6f}",
                flush=True,
            )


@torch.no_grad()
def gradient_statistics(model):
    groups = defaultdict(list)
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            groups[parameter_group(name)].append(parameter.grad)
    result = {}
    for name, gradients in groups.items():
        square = sum(g.float().square().sum() for g in gradients)
        count = sum(g.numel() for g in gradients)
        result[f"gradient_norm/{name}"] = square.sqrt()
        result[f"gradient_rms/{name}"] = (square / count).sqrt()
    return result


@torch.no_grad()
def update_statistics(model, before):
    numerators, denominators = defaultdict(list), defaultdict(list)
    for name, parameter in model.named_parameters():
        group = parameter_group(name)
        numerators[group].append((parameter - before[name]).float().square().sum())
        denominators[group].append(before[name].float().square().sum())
    result = {}
    for name in numerators:
        delta, weight = sum(numerators[name]).sqrt(), sum(denominators[name]).sqrt()
        result[f"update_norm/{name}"] = delta
        if weight > 1e-12:
            result[f"update_to_weight/{name}"] = delta / weight
    return result


def shared_gradient_alignment(loss, taps, model):
    """Category-only path VJPs; the standalone model has no item adapter."""
    endpoints = (taps["history_category"], taps["candidate_category"])
    downstream = torch.autograd.grad(
        loss, endpoints, retain_graph=True, allow_unused=True
    )
    contributions = []
    for endpoint, derivative in zip(endpoints, downstream):
        contribution = (
            None
            if derivative is None
            else torch.autograd.grad(
                endpoint,
                model.category.weight,
                grad_outputs=derivative.detach(),
                retain_graph=True,
                allow_unused=True,
            )[0]
        )
        contributions.append(contribution)
    if any(value is None for value in contributions):
        return {}
    history, candidate = [value.detach().float().flatten() for value in contributions]
    hn, cn = history.norm(), candidate.norm()
    if hn <= 1e-12 or cn <= 1e-12:
        return {}
    return {
        "alignment_microbatch/category/cosine": (history @ candidate) / (hn * cn),
        "alignment_microbatch/category/history_norm": hn,
        "alignment_microbatch/category/candidate_norm": cn,
    }


__all__ = [
    "RunLogger",
    "activation_statistics",
    "gradient_statistics",
    "parameter_snapshot",
    "shared_gradient_alignment",
    "update_statistics",
]
