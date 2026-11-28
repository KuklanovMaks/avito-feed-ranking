"""Small notebook helpers; expensive operations remain explicit at the call site."""

from dataclasses import replace

import torch

from .checkpoint import read_checkpoint, source_digest
from .config import ModelConfig, TrainConfig
from .data import make_loader
from .knots import knots_digest
from .sampling import FeedBatchSampler


def _checked_checkpoint(checkpoint):
    saved = read_checkpoint(checkpoint)
    metadata = saved["metadata"]
    if metadata["source_digest"] != source_digest():
        raise ValueError("Source files differ from the selected development recipe.")
    if metadata["torch_version"] != torch.__version__:
        raise ValueError("Use the PyTorch version recorded in the development recipe.")
    if knots_digest(saved["knots"]) != metadata["knots_digest"]:
        raise ValueError("Checkpoint knots disagree with its recipe.")
    return saved


def resume_recipe(last_checkpoint):
    """Read the saved recipe; fit(resume=...) restores weights, AdamW and RNG."""
    saved = _checked_checkpoint(last_checkpoint)
    if saved.get("inference_only"):
        raise ValueError("Resuming requires last.pt, not inference-only best.pt.")
    metadata = saved["metadata"]
    return (
        ModelConfig(**metadata["model"]),
        TrainConfig(**metadata["training"]),
        saved["knots"],
    )


def refit_recipe(best_checkpoint):
    """Freeze preprocessing, code, configuration and duration from selected development."""
    saved = _checked_checkpoint(best_checkpoint)
    metadata = saved["metadata"]
    if saved.get("best_progress") is None:
        raise ValueError("Refit requires a checkpoint selected on validation.")
    config = replace(
        TrainConfig(**metadata["training"]),
        epochs=saved["best_progress"],
        clearml_task="feed-ranker-v1-refit",
    )
    return ModelConfig(**metadata["model"]), config, saved["knots"]


def ranking_loader(dataset, config, training=True):
    sampler = FeedBatchSampler(
        dataset,
        logical_batch=config.logical_batch,
        micro_batch=config.micro_batch,
        attention_budget=config.attention_budget,
        seed=config.seed,
        training=training,
    )
    return make_loader(
        dataset,
        sampler,
        workers=config.workers,
        prefetch_factor=config.prefetch_factor,
        seed=config.seed,
    )
