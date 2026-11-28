"""Candidate/history geometry from the existing prepared batch, without labels.

Vectors must be the existing unit vectors from prepare_batch. All reductions use
FP32. Real-event masks are distinct from embedding validity. No window or elapsed
time is inferred. Known repeated items receive weight 1 / cached multiplicity;
unknown item IDs remain separate events because they cannot be deduplicated.
"""

import numpy as np

FEATURE_NAMES = (
    "history_max_cosine",
    "history_item_balanced_mean_cosine",
    "history_item_balanced_ordinal_mean_cosine",
    "best_match_reciprocal_ordinal",
    "positive_cosine_support_log1p",
    "positive_cosine_reciprocal_ordinal",
    "same_category_max_cosine",
    "same_category_item_balanced_ordinal_mean_cosine",
    "same_category_positive_cosine_fraction",
    "same_category_vector_support_log1p",
    "latest_type_max_cosine",
    "latest_type_item_balanced_ordinal_mean_cosine",
    "latest_source_max_cosine",
    "latest_source_item_balanced_ordinal_mean_cosine",
    "history_geometry_available",
    "same_category_geometry_available",
    "latest_type_geometry_available",
    "latest_source_geometry_available",
)


def history_candidate_features_numpy(batch, candidate_chunk=32):
    """NumPy implementation; same keys/shapes as the current prepared batch."""
    if candidate_chunk < 1:
        raise ValueError("candidate_chunk must be positive")
    cm = np.asarray(batch["candidate_mask"], dtype=bool)
    hm = np.asarray(batch["history_mask"], dtype=bool)
    result = np.zeros((*cm.shape, len(FEATURE_NAMES)), dtype=np.float32)
    if hm.shape[1] == 0 or cm.shape[1] == 0:
        return result
    cv = cm & np.asarray(batch["candidate_valid"], dtype=bool)
    hv = hm & np.asarray(batch["history_valid"], dtype=bool)
    candidate = np.where(
        cv[..., None], np.asarray(batch["candidate_vector"], np.float32), 0
    )
    history = np.where(
        hv[..., None], np.asarray(batch["history_vector"], np.float32), 0
    )
    aux = np.asarray(batch["history_aux"], np.float32)
    multiplicity = np.maximum(np.expm1(np.where(hm, aux[..., 1], 0)), 1)
    balance = np.where(hv, np.where(aux[..., 0] > 0, 1 / multiplicity, 1), 0)
    ordinal = 1 / (np.arange(hm.shape[1], dtype=np.float32) + 1)
    weights = balance * ordinal[None, :]
    hc = np.asarray(batch["history_category"])
    cc = np.asarray(batch["candidate_category"])
    anchor = hm.argmax(axis=1)
    rows = np.arange(len(hm))
    groups = []
    for name in ("history_type", "history_source"):
        codes = np.asarray(batch[name])
        groups.append(
            hv & hm.any(axis=1)[:, None] & (codes == codes[rows, anchor, None])
        )

    for start in range(0, cm.shape[1], candidate_chunk):
        stop = min(start + candidate_chunk, cm.shape[1])
        valid_candidate = cv[:, start:stop]
        cosine = np.clip(candidate[:, start:stop] @ history.swapaxes(1, 2), -1, 1)
        full = np.broadcast_to(hv[:, None, :], cosine.shape)
        same = (
            full
            & (cc[:, start:stop, None] > 0)
            & (cc[:, start:stop, None] == hc[:, None, :])
        )

        def reduce(group, cosine=cosine, valid_candidate=valid_candidate):
            available = group.any(axis=-1) & valid_candidate
            maximum = np.where(group, cosine, -np.inf).max(axis=-1)
            maximum = np.where(available, maximum, 0)
            weighted = group * weights[:, None, :]
            mean = (cosine * weighted).sum(axis=-1) / np.maximum(
                weighted.sum(axis=-1), 1e-12
            )
            return maximum, mean, available

        maximum, ordinal_mean, available = reduce(full)
        full_weight = balance[:, None, :]
        mean = (cosine * full_weight).sum(axis=-1) / np.maximum(
            full_weight.sum(axis=-1), 1e-12
        )
        tied_best = full & (cosine == maximum[..., None])
        best_ordinal = (tied_best * ordinal).sum(axis=-1) / np.maximum(
            tied_best.sum(axis=-1), 1
        )
        positive = np.square(np.maximum(cosine, 0)) * full_weight
        support = positive.sum(axis=-1)
        matched_ordinal = (positive * ordinal).sum(axis=-1) / np.maximum(support, 1e-12)
        cat_max, cat_mean, cat_available = reduce(same)
        cat_fraction = (positive * same).sum(axis=-1) / np.maximum(support, 1e-12)
        cat_count = (same * full_weight).sum(axis=-1)
        type_max, type_mean, type_available = reduce(groups[0][:, None, :])
        source_max, source_mean, source_available = reduce(groups[1][:, None, :])
        block = np.stack(
            [
                maximum,
                mean,
                ordinal_mean,
                best_ordinal,
                np.log1p(support),
                matched_ordinal,
                cat_max,
                cat_mean,
                cat_fraction,
                np.log1p(cat_count),
                type_max,
                type_mean,
                source_max,
                source_mean,
                available,
                cat_available,
                type_available,
                source_available,
            ],
            axis=-1,
        ).astype(np.float32)
        result[:, start:stop] = np.where(valid_candidate[..., None], block, 0)
    return result


def history_candidate_features_torch(batch, candidate_chunk=32):
    """Pure Torch counterpart; no autograd graph, CPU conversion or index lookup."""
    import torch

    if candidate_chunk < 1:
        raise ValueError("candidate_chunk must be positive")
    cm, hm = batch["candidate_mask"], batch["history_mask"]
    with torch.no_grad(), torch.autocast(device_type=cm.device.type, enabled=False):
        result = torch.zeros(
            (*cm.shape, len(FEATURE_NAMES)), device=cm.device, dtype=torch.float32
        )
        if hm.shape[1] == 0 or cm.shape[1] == 0:
            return result
        cv, hv = cm & batch["candidate_valid"], hm & batch["history_valid"]
        candidate = batch["candidate_vector"].float().masked_fill(~cv[..., None], 0)
        history = batch["history_vector"].float().masked_fill(~hv[..., None], 0)
        aux = batch["history_aux"].float()
        multiplicity = aux[..., 1].masked_fill(~hm, 0).expm1().clamp_min(1)
        balance = torch.where(aux[..., 0] > 0, multiplicity.reciprocal(), 1.0)
        balance = balance.masked_fill(~hv, 0)
        ordinal = (
            torch.arange(hm.shape[1], device=cm.device, dtype=torch.float32) + 1
        ).reciprocal()
        weights = balance * ordinal[None, :]
        hc, cc = batch["history_category"], batch["candidate_category"]
        anchor = hm.long().argmax(dim=1)
        rows = torch.arange(len(hm), device=cm.device)
        groups = []
        for name in ("history_type", "history_source"):
            codes = batch[name]
            groups.append(
                hv & hm.any(dim=1)[:, None] & (codes == codes[rows, anchor, None])
            )

        for start in range(0, cm.shape[1], candidate_chunk):
            stop = min(start + candidate_chunk, cm.shape[1])
            valid_candidate = cv[:, start:stop]
            cosine = torch.bmm(candidate[:, start:stop], history.transpose(1, 2)).clamp(
                -1, 1
            )
            full = hv[:, None, :].expand_as(cosine)
            same = (
                full
                & (cc[:, start:stop, None] > 0)
                & (cc[:, start:stop, None] == hc[:, None, :])
            )

            def reduce(group, cosine=cosine, valid_candidate=valid_candidate):
                available = group.any(dim=-1) & valid_candidate
                maximum = cosine.masked_fill(~group, -torch.inf).amax(dim=-1)
                maximum = maximum.masked_fill(~available, 0)
                weighted = group * weights[:, None, :]
                mean = (cosine * weighted).sum(dim=-1) / weighted.sum(dim=-1).clamp_min(
                    1e-12
                )
                return maximum, mean, available

            maximum, ordinal_mean, available = reduce(full)
            full_weight = balance[:, None, :]
            mean = (cosine * full_weight).sum(dim=-1) / full_weight.sum(
                dim=-1
            ).clamp_min(1e-12)
            tied_best = full & (cosine == maximum[..., None])
            best_ordinal = (tied_best * ordinal).sum(dim=-1) / tied_best.sum(
                dim=-1
            ).clamp_min(1)
            positive = cosine.clamp_min(0).square() * full_weight
            support = positive.sum(dim=-1)
            matched_ordinal = (positive * ordinal).sum(dim=-1) / support.clamp_min(
                1e-12
            )
            cat_max, cat_mean, cat_available = reduce(same)
            cat_fraction = (positive * same).sum(dim=-1) / support.clamp_min(1e-12)
            cat_count = (same * full_weight).sum(dim=-1)
            type_max, type_mean, type_available = reduce(groups[0][:, None, :])
            source_max, source_mean, source_available = reduce(groups[1][:, None, :])
            block = torch.stack(
                [
                    maximum,
                    mean,
                    ordinal_mean,
                    best_ordinal,
                    support.log1p(),
                    matched_ordinal,
                    cat_max,
                    cat_mean,
                    cat_fraction,
                    cat_count.log1p(),
                    type_max,
                    type_mean,
                    source_max,
                    source_mean,
                    available.float(),
                    cat_available.float(),
                    type_available.float(),
                    source_available.float(),
                ],
                dim=-1,
            )
            result[:, start:stop] = block.masked_fill(~valid_candidate[..., None], 0)
        return result
