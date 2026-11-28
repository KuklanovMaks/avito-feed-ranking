"""Sparse diagnostics without extra objectives or optimizer updates."""

import json
import math
import time
import warnings
from collections import defaultdict
from pathlib import Path

import torch


class RunLogger:
    def __init__(self, directory, config, metadata, resume_step=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        metrics_path = self.directory / "metrics.jsonl"
        if resume_step is not None and metrics_path.exists():
            archive = self.directory / f"metrics_before_resume_{resume_step}.jsonl"
            if archive.exists():
                archive = (
                    self.directory / f"metrics_before_resume_{resume_step}_{time.time_ns()}.jsonl"
                )
            metrics_path.rename(archive)
            with (
                archive.open(encoding="utf-8") as previous,
                metrics_path.open("w", encoding="utf-8") as current,
            ):
                for line in previous:
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        if line.endswith("\n"):
                            raise
                        warnings.warn(
                            f"Ignoring incomplete final metrics record; archived in {archive}.",
                            RuntimeWarning,
                        )
                        break
                    if record["step"] < resume_step:
                        current.write(line if line.endswith("\n") else line + "\n")
        self.stream = metrics_path.open("a", encoding="utf-8")
        self.writer = None
        self.task = None
        if config.tensorboard:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(self.directory / "tensorboard"), purge_step=resume_step)
        if config.clearml_project:
            from clearml import Task

            Task.set_random_seed(None)
            self.task = Task.init(
                project_name=config.clearml_project,
                task_name=config.clearml_task,
                reuse_last_task_id=False,
                auto_connect_frameworks=False,
                auto_connect_arg_parser=False,
                auto_resource_monitoring=False,
            )
            self.task.connect(metadata, name="recipe")
        (self.directory / "recipe.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

    def scalars(self, values, step):
        values = {key: float(value) for key, value in values.items()}
        if any(not math.isfinite(value) for value in values.values()):
            raise FloatingPointError(f"Nonfinite diagnostic at optimizer step {step}")
        self.stream.write(json.dumps({"step": step, **values}) + "\n")
        self.stream.flush()
        for name, value in values.items():
            if self.writer:
                self.writer.add_scalar(name, value, step)
            if self.task:
                title, _, series = name.partition("/")
                self.task.get_logger().report_scalar(title, series or "value", value, step)

    def close(self):
        self.stream.close()
        if self.writer:
            self.writer.close()
        if self.task:
            self.task.close()


def parameter_group(name):
    parts = name.split(".")
    if len(parts) > 2 and parts[1] == "blocks":
        return ".".join(parts[:3])
    return parts[0]


@torch.no_grad()
def gradient_statistics(model):
    groups = defaultdict(list)
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            groups[parameter_group(name)].append(parameter.grad)
    result = {}
    for name, gradients in groups.items():
        square = sum(gradient.float().square().sum() for gradient in gradients)
        count = sum(gradient.numel() for gradient in gradients)
        result[f"gradient_norm/{name}"] = square.sqrt()
        result[f"gradient_rms/{name}"] = (square / count).sqrt()
    return result


@torch.no_grad()
def parameter_snapshot(model):
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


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
        # Initially zero gates/null vectors have no meaningful relative update.
        if weight > 1e-12:
            result[f"update_to_weight/{name}"] = delta / weight
    return result


def activation_statistics(model):
    result = {}
    for name, module in model.named_modules():
        for statistic, value in getattr(module, "stats", {}).items():
            result[f"activation/{name or 'model'}/{statistic}"] = value.detach()
    return result


def shared_gradient_alignment(loss, taps, model):
    """Path-specific VJPs on one microbatch, not a whole-step conflict estimator.

    Both paths use the same final loss and shared parameter coordinates. Extra
    autograd.grad calls do not populate .grad or introduce another loss.
    """
    result = {}
    families = [
        ("item_adapter", "history", "candidate", model.item_adapter.weight),
        ("category", "history_category", "candidate_category", model.category.weight),
    ]
    for family, history_key, candidate_key, parameter in families:
        endpoints = (taps[history_key], taps[candidate_key])
        downstream = torch.autograd.grad(loss, endpoints, retain_graph=True, allow_unused=True)
        contributions = []
        for endpoint, derivative in zip(endpoints, downstream):
            contribution = (
                None
                if derivative is None
                else torch.autograd.grad(
                    endpoint,
                    parameter,
                    grad_outputs=derivative.detach(),
                    retain_graph=True,
                    allow_unused=True,
                )[0]
            )
            contributions.append(contribution)
        if any(value is None for value in contributions):
            continue
        history, candidate = [value.detach().float().flatten() for value in contributions]
        hn, cn = history.norm(), candidate.norm()
        if hn <= 1e-12 or cn <= 1e-12:
            continue
        result[f"alignment_microbatch/{family}/cosine"] = (history @ candidate) / (hn * cn)
        result[f"alignment_microbatch/{family}/history_norm"] = hn
        result[f"alignment_microbatch/{family}/candidate_norm"] = cn
    return result
