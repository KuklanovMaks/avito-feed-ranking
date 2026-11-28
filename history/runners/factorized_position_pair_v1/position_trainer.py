"""Native resume first; then explicit three-scalar optimizer migration and hooks."""

import json
from pathlib import Path

import numpy as np
import torch
from common import sha
from position_runtime import (
    BIAS_NAME,
    PositionLogger,
    attach_position,
    position_runtime,
)
from training import SignalTrainer

from avito_ranker.checkpoint import read_checkpoint, rng_state


def same_rng(left, right):
    return (
        left["python"] == right["python"]
        and left["numpy"][0] == right["numpy"][0]
        and np.array_equal(left["numpy"][1], right["numpy"][1])
        and left["numpy"][2:] == right["numpy"][2:]
        and torch.equal(left["torch"], right["torch"])
        and (
            (left["cuda"] is None and right["cuda"] is None)
            or (
                left["cuda"] is not None
                and right["cuda"] is not None
                and len(left["cuda"]) == len(right["cuda"])
                and all(torch.equal(a, b) for a, b in zip(left["cuda"], right["cuda"]))
            )
        )
    )


class PositionTrainer(SignalTrainer):
    def __init__(self, *args, position_identity, arm, **kwargs):
        self.position_identity, self.arm, self.position_migration = (
            position_identity,
            arm,
            None,
        )
        super().__init__(*args, **kwargs)

    def _metadata(self):
        attached = hasattr(self.model, BIAS_NAME)
        return {
            **super()._metadata(),
            "position_pair": {
                "identity": self.position_identity,
                "arm": self.arm,
                "start_step": 17906,
                "end_step": 26859,
                "effective_training_score": "s+b(raw_pos)"
                if self.arm == "position_ce"
                else "s",
                "validation_and_inference_score": "s, original ordinary CE/full macro NDCG",
                "relevance_model_configuration": "metadata.model describes the unchanged relevance model",
                "extra_state_keys": [BIAS_NAME] if attached else [],
                "optimizer_groups": len(self.optimizer.param_groups),
                "migration": self.position_migration,
                "runtime": "Scoped training forward hook and third-group AdamW step-pre-hook; restored in finally.",
                "inherited_best_may_precede_phase": True,
                "partial_resume": "Not implemented: fail closed; only an original pinned epoch2 parent is accepted.",
            },
        }

    def _resume(self, path, extend_to_epochs=None):
        saved = read_checkpoint(path)
        if (
            "position_pair" in saved["metadata"]
            or "loss_pair" in saved["metadata"]
            or sha(path) != self.position_identity["parent_sha256"]
            or saved["step"] != 17906
            or extend_to_epochs != 3
            or json.dumps(saved["metadata"], sort_keys=True)
            != json.dumps(self.position_identity["parent_metadata"], sort_keys=True)
        ):
            raise ValueError(
                "Only the exact original epoch2 parent is accepted; position/loss partial resume is unsupported."
            )
        del saved
        # Strict original model/training/data/source/knots/torch checks are untouched.
        super()._resume(Path(path), extend_to_epochs=extend_to_epochs)
        before_rng = rng_state()
        self.position_migration = attach_position(self.model, self.optimizer)
        if self.best_model is not None:
            self.best_model = {**self.best_model, BIAS_NAME: torch.zeros(3)}
            self._save("best.pt")
        if not same_rng(before_rng, rng_state()):
            raise ValueError("Position migration changed restored RNG state.")

    def _train_epoch(self, *args, **kwargs):
        original_logger = self.logger
        self.logger = PositionLogger(
            original_logger, self.model, self.optimizer, self.arm
        )
        try:
            with position_runtime(self.model, self.optimizer, self.arm):
                return super()._train_epoch(*args, **kwargs)
        finally:
            self.logger = original_logger
