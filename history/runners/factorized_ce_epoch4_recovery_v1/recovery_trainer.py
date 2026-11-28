"""Permit only OWN partial CE4 resume; the native numerical training is unchanged."""

from common import sha
from floor_trainer import FloorTrainer
from recovery_contract import canonical, expected_metadata, validate_last
from training import SignalTrainer

from avito_ranker.checkpoint import read_checkpoint


class RecoveryTrainer(FloorTrainer):
    def __init__(self, *args, resume_sha256, **kwargs):
        self.resume_sha256 = resume_sha256
        super().__init__(*args, **kwargs)

    def _resume(self, path, extend_to_epochs=None):
        if extend_to_epochs is not None or canonical(self.config.epochs) != "4":
            raise ValueError(
                "Own CE4 recovery keeps stop4; it never extends or restarts LR."
            )
        saved = read_checkpoint(path)
        validate_last(saved, self.floor_identity, self.resume_sha256, sha(path))
        del saved
        # Bypass only FloorTrainer's fresh CE3-parent restriction. SignalTrainer
        # uses native strict model/knots/data/config/version checks and restores
        # model, named-order Adam slots, cursor, best state and RNG without updates.
        SignalTrainer._resume(self, path)
        if canonical(self._metadata()) != canonical(
            expected_metadata(self.floor_identity)
        ):
            raise ValueError("Own recovery altered the original CE4 metadata.")
