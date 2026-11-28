"""Deterministic scalar inputs; targets and identifiers never enter the matrix."""

import numpy as np


def feature_names(feature_set, exposure):
    from avito_ranker.schema import CANDIDATE_CONTINUOUS, SHARED_CONTINUOUS

    names = [
        *CANDIDATE_CONTINUOUS,
        "history_category_seen",
        "candidate_vector_valid",
        "candidate_id_known",
        *SHARED_CONTINUOUS,
        "user_vector_valid",
        "user_id_known",
        "hour_sin",
        "hour_cos",
        "candidate_category",
    ]
    if feature_set == "full":
        names += [f"same_category_type_fraction_{i}" for i in range(11)]
        names += [f"same_category_source_fraction_{i}" for i in range(31)]
        names += ["candidate_log_norm", "user_log_norm"]
        names += ["recent_category_share", "recent_category_available"]
        if exposure:
            names += ["prior_exposure_logcount", "first_observed_logage", "prior_seen"]
    return names


def event_fractions(batch):
    """Same-category empirical distributions, the raw inputs behind learned summaries."""
    category = batch["history_category"].numpy()
    known = batch["history_mask"].numpy() & (category > 0)
    candidate = batch["candidate_category"].numpy()
    mask = batch["candidate_mask"].numpy()
    result = np.zeros((*mask.shape, 42), dtype=np.float32)
    for row in range(len(mask)):
        counts = np.bincount(category[row, known[row]], minlength=54)
        tables = []
        for name, levels in (("history_type", 11), ("history_source", 31)):
            code = batch[name].numpy()[row, known[row]]
            joint = category[row, known[row]].astype(np.int64) * levels + code
            table = np.bincount(joint, minlength=54 * levels).reshape(54, levels)
            tables.append(table / np.maximum(counts[:, None], 1))
        result[row] = np.concatenate(tables, axis=1)[candidate[row]]
    result[~mask] = 0
    return result[mask]


def scalar_matrix(batch, feature_set, exposure):
    from avito_ranker.numeric import recent_category_features

    mask = batch["candidate_mask"]
    owners = mask.nonzero(as_tuple=True)[0]
    parts = [
        batch["candidate_numeric"][mask].numpy(),
        batch["shared_numeric"][owners].numpy(),
        batch["candidate_category"][mask].numpy()[:, None],
    ]
    if feature_set == "full":
        parts += [
            event_fractions(batch),
            batch["candidate_log_norm"][mask].numpy()[:, None],
            batch["user_log_norm"][owners].numpy()[:, None],
            recent_category_features(batch)[mask].numpy(),
        ]
        if exposure:
            parts.append(batch["candidate_exposure"][mask].numpy())
    matrix = np.concatenate(parts, axis=1).astype(np.float32, copy=False)
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite scalar inputs")
    return matrix
