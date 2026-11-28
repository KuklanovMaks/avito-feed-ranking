"""Exact 46 non-population extras from the frozen CatBoost full80 matrix.

Order is full80 columns31:77: type11, source31, candidate/user bounded log
norms, harmonic category share and its availability. The final exposure3 are
deliberately absent. Input must retain norms from raw int8 vectors; norms of the
already normalized unit vectors cannot substitute for those prepared fields.
"""

import torch

FEATURE_NAMES = (
    *(f"same_category_type_fraction_{i}" for i in range(11)),
    *(f"same_category_source_fraction_{i}" for i in range(31)),
    "candidate_log_norm",
    "user_log_norm",
    "recent_category_share",
    "recent_category_available",
)
CB_FEATURE_SOURCE_SHA256 = (
    "ad843632a62c99f6ddbe989f51ed6bb0257d966c91425a8f7e30d8310e69c867"
)
CB_PREPARATION_SOURCE_SHA256 = (
    "b2a6bde7f96f6a7286371f525090e98604b4e512c6c32f696a3ef2da62b45535"
)


def _event_fractions(batch):
    history = batch["history_category"].long()
    mask = batch["candidate_mask"].bool()
    known = batch["history_mask"].bool() & (history > 0)
    category = history.masked_fill(~known, 0)
    candidates = batch["candidate_category"].long().masked_fill(~mask, 0)
    counts = torch.zeros((len(mask), 54), device=mask.device, dtype=torch.float32)
    counts.scatter_add_(1, category, known.float())
    tables = []
    for name, levels in (("history_type", 11), ("history_source", 31)):
        # Source/type0 are real codes. Only padding and unknown category disappear.
        codes = batch[name].long().masked_fill(~known, 0)
        joint = category * levels + codes
        table = counts.new_zeros((len(mask), 54 * levels))
        table.scatter_add_(1, joint, known.float())
        table = table.reshape(len(mask), 54, levels) / counts.clamp_min(1)[..., None]
        tables.append(table.gather(1, candidates[..., None].expand(-1, -1, levels)))
    return torch.cat(tables, dim=-1).masked_fill(~mask[..., None], 0)


def _recent_category(batch):
    """Same frozen ordinal formula as the CB builder; no embedding-valid filter."""
    history = batch["history_category"].long()
    mask = batch["candidate_mask"].bool()
    known = batch["history_mask"].bool() & (history > 0)
    category = history.masked_fill(~known, 0)
    candidate = batch["candidate_category"].long().masked_fill(~mask, 0)
    age = torch.arange(history.shape[1], device=mask.device, dtype=torch.float32)
    weights = known.float() / (age + 1)[None, :]
    total = weights.sum(1)
    mass = weights.new_zeros((len(mask), 54))
    mass.scatter_add_(1, category, weights)
    available = mask & (candidate > 0) & (total[:, None] > 0)
    share = mass.gather(1, candidate) / total.clamp_min(1e-12)[:, None]
    share = share.clamp(0, 1).masked_fill(~available, 0)
    return torch.stack([share, available.float()], dim=-1)


@torch.no_grad()
def cb_extra_features(batch):
    """B x M x46 FP32, fixed/no-grad, complete candidate mask preserved.

    Fractions count every real known-category event, including events without
    embeddings; repeated events retain their original multiplicity. Missingness
    uses the same zero conventions/common validity inputs as CatBoost. The only
    new explicit availability coordinate is the existing recent-category flag.
    """
    mask = batch["candidate_mask"].bool()
    with torch.autocast(device_type=mask.device.type, enabled=False):
        fractions = _event_fractions(batch)
        candidate_norm = batch["candidate_log_norm"].float()
        user_norm = batch["user_log_norm"].float()[:, None].expand_as(candidate_norm)
        norms = torch.stack([candidate_norm, user_norm], dim=-1)
        result = torch.cat([fractions, norms, _recent_category(batch)], dim=-1)
        return result.masked_fill(~mask[..., None], 0)
