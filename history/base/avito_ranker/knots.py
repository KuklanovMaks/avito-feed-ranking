"""Train-only quantile fitting; the selected feed and candidate sample is reproducible."""

import hashlib
import json
from pathlib import Path

import numpy as np

from .data import feed_progress, make_loader
from .features import prepare_batch
from .sampling import FeedBatchSampler
from .schema import CANDIDATE_CONTINUOUS, SCHEMA_VERSION, SHARED_CONTINUOUS


def load_knots(path):
    result = json.loads(Path(path).read_text())
    if result["schema"] != SCHEMA_VERSION:
        raise ValueError("Knots do not match the feature schema.")
    if (
        result["features"] != list(CANDIDATE_CONTINUOUS + SHARED_CONTINUOUS)
        or len(result["edges"]) != 23
    ):
        raise ValueError("Knots use a different feature order.")
    for edges in result["edges"]:
        if edges and (
            len(edges) < 2 or not np.isfinite(edges).all() or not (np.diff(edges) > 0).all()
        ):
            raise ValueError("Nonempty knot grids must be finite and strictly increasing.")
    return result


def knots_digest(knots):
    return hashlib.sha256(json.dumps(knots, sort_keys=True).encode()).hexdigest()


def fit_knots(dataset, store, path, sample_feeds=100_000, bins=32, seed=42, workers=4):
    """Sample feeds from all train rows, regardless of targets; one candidate per feed."""
    if any(m["split"] != "train" for m in dataset.manifests):
        raise ValueError("Development knots must be fit on train only.")
    store.validate_dataset(dataset)
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Keep fitted knots immutable; choose a new path: {path}")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=min(sample_feeds, len(dataset)), replace=False)
    sampler = FeedBatchSampler(dataset, training=False, indices=indices)
    loader = make_loader(dataset, sampler, workers=workers, seed=seed)
    values, availability = [], []
    for batch in feed_progress(loader, "Fit train quantiles"):
        b = prepare_batch(batch, store)
        sizes = b["candidate_mask"].sum(1).cpu().numpy()
        selected = (rng.random(len(sizes)) * sizes).astype(np.int64)
        rows = np.arange(len(sizes))
        candidates = b["candidate_numeric"][..., :16].cpu().numpy()[rows, selected]
        candidate_masks = b["candidate_available"].cpu().numpy()[rows, selected]
        values.append(
            np.concatenate([candidates, b["shared_numeric"][:, :7].cpu().numpy()], axis=1)
        )
        availability.append(
            np.concatenate([candidate_masks, b["shared_available"].cpu().numpy()], axis=1)
        )
    values, availability = np.concatenate(values), np.concatenate(availability)
    edges, support = [], []
    for i in range(23):
        observed = values[availability[:, i], i]
        grid = (
            np.unique(np.quantile(observed, np.linspace(0, 1, bins + 1)).astype(np.float32))
            if len(observed)
            else []
        )
        edges.append(np.asarray(grid).tolist() if len(grid) >= 2 else [])
        support.append(int(len(observed)))
    result = {
        "schema": SCHEMA_VERSION,
        "seed": seed,
        "sample_feeds": len(indices),
        "max_bins": bins,
        "features": list(CANDIDATE_CONTINUOUS + SHARED_CONTINUOUS),
        "edges": edges,
        "observations": support,
        "sources": [m["fingerprint"] for m in dataset.manifests],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
