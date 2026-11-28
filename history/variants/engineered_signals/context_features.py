"""Twenty target-free, permutation-equivariant candidate-set statistics.

Inputs are the complete padded feed, never independent candidate minibatches.
Values and availability are returned separately; unavailable values are zero.
Category 0 is unknown, not a common category. Identical vectors remain separate
displayed competitors. These features do not imply that similar items are bad.
"Best other" denotes the largest numerical f value, not known relevance.
"""

from typing import NamedTuple

import torch

FEATURE_NAMES = (
    *(f"category_midrank_f{i}" for i in range(1, 6)),
    *(f"category_robust_center_f{i}" for i in range(1, 6)),
    "category_best_other_margin_f1",
    "category_best_other_margin_f5",
    "semantic_nearest_cosine",
    "semantic_top3_mean_cosine",
    "semantic_mean_cosine",
    "semantic_std_cosine",
    "same_category_nearest_cosine",
    "same_category_mean_cosine",
    "semantic_neighbor_count_log1p",
    "same_category_neighbor_count_log1p",
)


class ContextFeatures(NamedTuple):
    values: torch.Tensor
    available: torch.Tensor


class GroupStatistics(NamedTuple):
    rank: torch.Tensor
    median: torch.Tensor
    iqr: torch.Tensor
    best_other: torch.Tensor
    count: torch.Tensor


def _quantile(ordered, starts, counts, probability):
    position = starts + probability * (counts - 1).clamp_min(0)
    low = position.floor().long()
    high = position.ceil().long()
    return torch.lerp(ordered.gather(1, low), ordered.gather(1, high), position - low)


def _boundaries(changed, positions):
    starts = torch.where(changed, positions, 0).cummax(1).values
    ends_changed = torch.cat([changed[:, 1:], torch.ones_like(changed[:, :1])], dim=1)
    ends = torch.where(ends_changed, positions, positions.shape[1] - 1)
    ends = ends.flip(1).cummin(1).values.flip(1)
    return starts, ends


def _group_statistics(values, groups, present):
    """Stable lexicographic sorting; ties share ranks, irrespective of input order."""
    width = values.shape[1]
    safe = values.masked_fill(~present, 0)
    keys = groups.masked_fill(~present, torch.iinfo(torch.int64).max)
    by_value = safe.argsort(dim=1, stable=True)
    by_group = keys.gather(1, by_value).argsort(dim=1, stable=True)
    order = by_value.gather(1, by_group)
    ordered, keys = safe.gather(1, order), keys.gather(1, order)
    positions = torch.arange(width, device=values.device)[None].expand_as(groups)
    first = torch.ones_like(present[:, :1])
    new_group = torch.cat([first, keys[:, 1:] != keys[:, :-1]], dim=1)
    starts, ends = _boundaries(new_group, positions)
    counts = ends - starts + 1
    new_tie = new_group | torch.cat([first, ordered[:, 1:] != ordered[:, :-1]], dim=1)
    tie_starts, tie_ends = _boundaries(new_tie, positions)
    ranks = (tie_starts - starts + 0.5 * (tie_ends - tie_starts + 1)) / counts
    median = _quantile(ordered, starts, counts, 0.5)
    iqr = _quantile(ordered, starts, counts, 0.75) - _quantile(
        ordered, starts, counts, 0.25
    )
    other_index = torch.where(positions == ends, ends - 1, ends).maximum(starts)
    best_other = ordered.gather(1, other_index)

    def restore(value):
        return torch.empty_like(value).scatter_(1, order, value)

    return GroupStatistics(
        *(restore(x) for x in (ranks, median, iqr, best_other, counts))
    )


def _feed_iqr(values, present):
    ordered = values.masked_fill(~present, torch.inf).sort(dim=1).values
    ordered = ordered.masked_fill(~torch.isfinite(ordered), 0)
    counts = present.sum(1, keepdim=True)
    starts = torch.zeros_like(counts)
    return _quantile(ordered, starts, counts, 0.75) - _quantile(
        ordered, starts, counts, 0.25
    )


def _numeric_context(features, categories, mask):
    values = features.new_zeros((*mask.shape, 12), dtype=torch.float32)
    available = torch.zeros_like(values, dtype=torch.bool)
    for feature in range(5):
        raw = features[..., feature]
        finite = mask & torch.isfinite(raw)
        present = finite & (categories > 0)
        stats = _group_statistics(raw, categories, present)
        peers = present & (stats.count > 1)
        scale = torch.maximum(stats.iqr, 0.1 * _feed_iqr(raw, finite)).clamp_min(1e-6)
        values[..., feature] = stats.rank.masked_fill(~peers, 0)
        values[..., feature + 5] = ((raw - stats.median) / scale).clamp(-5, 5)
        available[..., feature] = peers
        available[..., feature + 5] = peers
        if feature in (0, 4):
            column = 10 + int(feature == 4)
            values[..., column] = ((raw - stats.best_other) / scale).clamp(-5, 5)
            available[..., column] = peers
    return values.masked_fill(~available, 0), available


def _semantic_context(vectors, categories, mask, valid, query_chunk):
    values = vectors.new_zeros((*mask.shape, 8), dtype=torch.float32)
    available = torch.zeros_like(values, dtype=torch.bool)
    valid = valid & mask & torch.isfinite(vectors).all(-1)
    vectors = vectors.masked_fill(~valid[..., None], 0)
    norm = torch.linalg.vector_norm(vectors, dim=-1)
    valid = valid & (norm > 0) & torch.isfinite(norm)
    unit = (vectors / norm.clamp_min(1e-12)[..., None]).masked_fill(
        ~valid[..., None], 0
    )
    width = mask.shape[1]
    indices = torch.arange(width, device=vectors.device)
    for start in range(0, width, query_chunk):
        end = min(start + query_chunk, width)
        query = slice(start, end)
        cosine = torch.bmm(unit[:, query], unit.transpose(1, 2)).clamp(-1, 1)
        peers = valid[:, query, None] & valid[:, None, :]
        peers = peers & (indices[start:end, None] != indices[None, :])
        count = peers.sum(-1)
        mean = cosine.masked_fill(~peers, 0).sum(-1) / count.clamp_min(1)
        centered = (cosine - mean[..., None]).masked_fill(~peers, 0)
        variance = centered.square_().sum(-1) / count.clamp_min(1)
        top = cosine.masked_fill(~peers, -torch.inf).topk(min(3, width), dim=-1).values
        top_mean = top.masked_fill(~torch.isfinite(top), 0).sum(-1)
        top_mean = top_mean / count.clamp(min=1, max=3)
        same = peers & (categories[:, query, None] == categories[:, None, :])
        same = same & (categories[:, query, None] > 0)
        same_count = same.sum(-1)
        same_mean = cosine.masked_fill(~same, 0).sum(-1) / same_count.clamp_min(1)
        same_max = cosine.masked_fill(~same, -torch.inf).amax(-1)
        values[:, query] = torch.stack(
            [
                top[..., 0],
                top_mean,
                mean,
                variance.sqrt(),
                same_max,
                same_mean,
                count.float().log1p(),
                same_count.float().log1p(),
            ],
            dim=-1,
        )
        available[:, query, :4] = (count > 0)[..., None]
        available[:, query, 4:6] = (same_count > 0)[..., None]
        available[:, query, 6] = valid[:, query]
        available[:, query, 7] = valid[:, query] & (categories[:, query] > 0)
    return values.masked_fill(~available, 0), available


@torch.no_grad()
def candidate_context(
    f_values, categories, vectors, mask, vector_valid, query_chunk=64
):
    """Return 20 FP32 scalars and their Boolean availability on the same device.

    f_values: B x M x 5; categories/mask/vector_valid: B x M;
    vectors: B x M x D, normally the existing 128-D candidate unit vectors.
    Only query rows are chunked: every query still sees the entire candidate set.
    """
    if mask.ndim != 2 or mask.shape[1] < 1 or query_chunk < 1:
        raise ValueError(
            "Expected padded nonzero-width feeds and a positive chunk size"
        )
    if vectors.ndim != 3 or vectors.shape[-1] < 1:
        raise ValueError("Vectors must have shape B x M x D with D positive")
    if f_values.shape != (*mask.shape, 5) or vectors.shape[:2] != mask.shape:
        raise ValueError("Feature/vector dimensions do not match the complete feed")
    if categories.shape != mask.shape or vector_valid.shape != mask.shape:
        raise ValueError("Category and availability masks must match the feed")
    with torch.autocast(device_type=f_values.device.type, enabled=False):
        mask, categories = mask.bool(), categories.long()
        numeric, numeric_valid = _numeric_context(f_values.float(), categories, mask)
        semantic, semantic_valid = _semantic_context(
            vectors.float(), categories, mask, vector_valid.bool(), query_chunk
        )
        return ContextFeatures(
            torch.cat([numeric, semantic], dim=-1),
            torch.cat([numeric_valid, semantic_valid], dim=-1),
        )


def from_prepared_batch(batch, query_chunk=64):
    """Adapter for V6 prepared tensors. Reads no user/history/target/position fields."""
    return candidate_context(
        batch["candidate_static"][..., :5],
        batch["candidate_category"],
        batch["candidate_vector"],
        batch["candidate_mask"],
        batch["candidate_valid"],
        query_chunk,
    )
