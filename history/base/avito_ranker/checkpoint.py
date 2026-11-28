"""Atomic local checkpoints with explicit RNG and consumed-batch state."""

import hashlib
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch


def source_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint(payload, path, mirror_dir=None):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)
    if mirror_dir is not None:
        destination = Path(mirror_dir) / path.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.with_suffix(".tmp")
        shutil.copyfile(path, staging)
        os.replace(staging, destination)


def read_checkpoint(path):
    """Only use this for our own trusted training checkpoints (includes RNG objects)."""
    return torch.load(path, map_location="cpu", weights_only=False)
