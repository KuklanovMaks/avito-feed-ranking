"""Additive lineage around the unchanged SignalTrainer resume and train loop."""

from pathlib import Path

from common import sha
from loss_runtime import NamedLossLogger, training_objective
from training import SignalTrainer

from avito_ranker.checkpoint import read_checkpoint


class LossTrainer(SignalTrainer):
    def __init__(self, *args, loss_identity, arm, **kwargs):
        self.loss_identity, self.arm = loss_identity, arm
        super().__init__(*args, **kwargs)

    def _metadata(self):
        return {
            **super()._metadata(),
            "loss_pair": {
                "identity": self.loss_identity,
                "arm": self.arm,
                "effective_training_objective": self.arm,
                "start_step": 17906,
                "end_step": 26859,
                "inherited_best_may_precede_loss_phase": True,
                "validation_objective": "original unweighted CE and full macro NDCG",
                "runtime_override": "trainer.feed_losses, scoped to _train_epoch; restored in finally",
            },
        }

    def _resume(self, path, extend_to_epochs=None):
        saved = read_checkpoint(path)
        if (
            sha(path) != self.loss_identity["parent_sha256"]
            or saved["metadata"].get("signal_campaign_sha256") != self.campaign_sha
            or "loss_pair" in saved["metadata"]
            or saved["step"] != 17906
            or extend_to_epochs != 3
        ):
            raise ValueError("Only the original immutable epoch2 parent is accepted.")
        del saved
        # All original model/training/data/source/knots/torch checks remain enabled.
        super()._resume(Path(path), extend_to_epochs=extend_to_epochs)

    def _train_epoch(self, *args, **kwargs):
        original_logger = self.logger
        self.logger = NamedLossLogger(original_logger, self.arm)
        try:
            with training_objective(
                self.arm, self.loss_identity["train_scale"]["scale"]
            ):
                return super()._train_epoch(*args, **kwargs)
        finally:
            self.logger = original_logger
