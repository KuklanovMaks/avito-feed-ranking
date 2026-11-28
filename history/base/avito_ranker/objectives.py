"""Feed-balanced listwise CE and the official binary, pessimistic-tie NDCG."""

import torch


def feed_losses(scores, target, mask):
    scores = scores.float()
    positive = (target == 1) & mask
    count = positive.sum(1)
    eligible = (count > 0) & (count < mask.sum(1))
    normalizer = scores.masked_fill(~mask, -torch.inf).logsumexp(1)
    positive_mean = scores.masked_fill(~positive, 0).sum(1) / count.clamp_min(1)
    return (normalizer - positive_mean)[eligible]


@torch.no_grad()
def ndcg_per_feed(scores, target, mask, cutoff=None):
    return ndcg_at_cutoffs(scores, target, mask, (cutoff,))[cutoff]


@torch.no_grad()
def ndcg_at_cutoffs(scores, target, mask, cutoffs=(None, 10, 30)):
    """Reuse one tie-aware ordering for all requested cutoffs."""
    labels = ((target == 1) & mask).to(torch.float64)
    # Secondary key first: negatives precede positives at exactly equal scores.
    secondary = torch.argsort(labels, dim=1, stable=True)
    primary = scores.masked_fill(~mask, -torch.inf).gather(1, secondary)
    order = secondary.gather(1, torch.argsort(primary, dim=1, descending=True, stable=True))
    ranked = labels.gather(1, order)
    discounts = 1 / torch.log2(
        torch.arange(scores.shape[1], device=scores.device, dtype=torch.float64) + 2
    )
    ideal_prefix = discounts.cumsum(0)
    positives = labels.sum(1).long()
    result = {}
    for cutoff in cutoffs:
        limit = scores.shape[1] if cutoff is None else min(cutoff, scores.shape[1])
        dcg = (ranked[:, :limit] * discounts[:limit]).sum(1)
        count = positives.clamp_max(limit)
        ideal = ideal_prefix[(count - 1).clamp_min(0)]
        result[cutoff] = torch.where(count > 0, dcg / ideal, torch.ones_like(dcg))
    return result
