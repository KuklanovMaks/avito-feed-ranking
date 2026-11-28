"""Native 19+11 features, with norms retained before unit normalization."""

import math

import torch

NORM_SCALE = math.log1p(128 * math.sqrt(128))


def prefix_address_repeat(indices, mask):
    """Log count of this observable address in events 0..j, including event j.

    Missing addresses contribute zero; they are not one repeated unknown item.
    This is an address proxy, not an exact raw-ID count for missing embeddings.
    """
    length = indices.shape[1]
    prefix = torch.ones(
        (length, length), device=indices.device, dtype=torch.bool
    ).tril()
    present = mask & (indices >= 0)
    same = indices[:, :, None] == indices[:, None, :]
    same &= prefix & present[:, :, None] & present[:, None, :]
    return same.sum(-1).float().log1p()


def _unit(vectors, present):
    norms = torch.linalg.vector_norm(vectors, dim=-1)
    valid = present & (norms > 0)
    unit = vectors / norms.clamp_min(1e-12).unsqueeze(-1)
    log_norm = norms.log1p() / NORM_SCALE
    return (
        unit.masked_fill(~valid.unsqueeze(-1), 0),
        valid,
        log_norm.masked_fill(~valid, 0),
    )


def cosine_summary(candidate, history, candidate_valid, history_valid):
    """Mean/max retain negative similarities; availability distinguishes empty support."""
    shape = (*candidate.shape[:2], 3)
    if history.shape[1] == 0:
        return candidate.new_zeros(shape)
    cosine = torch.bmm(candidate, history.transpose(1, 2))
    count = history_valid.sum(1)
    present = candidate_valid & (count[:, None] > 0)
    mean = cosine.masked_fill(~history_valid[:, None], 0).sum(-1)
    mean = mean / count[:, None].clamp_min(1)
    maximum = cosine.masked_fill(~history_valid[:, None], -torch.inf).amax(-1)
    return torch.stack(
        [
            mean.masked_fill(~present, 0),
            maximum.masked_fill(~present, 0),
            present.float(),
        ],
        dim=-1,
    )


@torch.no_grad()
def prepare_batch(batch, store):
    """Gather each bank once; retain the frozen native feature order and values."""
    with torch.autocast(device_type=store.device.type, enabled=False):
        return _prepare_batch(batch, store)


def _prepare_batch(batch, store):
    # Native feature construction is kept explicit to avoid a second bank gather.
    b = {
        key: value.to(store.device, non_blocking=True)
        if torch.is_tensor(value)
        else value
        for key, value in batch.items()
    }
    candidate_raw = store.gather(b["candidate_index"], b["split"])
    history_raw = store.gather(b["history_index"], b["split"])
    user_raw = b["user_vector"].float()
    candidate, cv, cn = _unit(
        candidate_raw, b["candidate_mask"] & (b["candidate_index"] >= 0)
    )
    history, hv, hn = _unit(history_raw, b["history_mask"] & (b["history_index"] >= 0))
    user, uv, un = _unit(
        user_raw, torch.ones(len(user_raw), device=store.device, dtype=torch.bool)
    )
    pair = cv & uv[:, None]
    cosine = (candidate * user[:, None]).sum(-1).masked_fill(~pair, 0)
    dot = (candidate_raw * user_raw[:, None]).sum(-1)
    logdot = (dot.sign() * dot.abs().log1p()).masked_fill(~pair, 0)
    recent_mask = hv[:, :10]
    recent_count = recent_mask.sum(1)
    recent_valid = cv & (recent_count[:, None] > 0)
    if history.shape[1]:
        similarities = torch.bmm(candidate, history[:, :10].transpose(1, 2))
        recent = similarities.masked_fill(~recent_mask[:, None], -torch.inf).amax(-1)
        recent = recent.masked_fill(~recent_valid, 0)
    else:
        recent = cosine.new_zeros(cosine.shape)
    static, flags, feed = b["candidate_static"], b["candidate_flags"], b["feed_static"]
    continuous = torch.cat(
        [
            static[..., :10],
            cosine[..., None],
            logdot[..., None],
            recent[..., None],
            static[..., 10:],
        ],
        dim=-1,
    )
    candidate_numeric = torch.cat(
        [
            continuous,
            flags[..., :1].float(),
            cv[..., None].float(),
            flags[..., 1:].float(),
        ],
        dim=-1,
    )
    shared = torch.stack(
        [
            feed[:, 0].log1p(),
            feed[:, 1].log1p(),
            feed[:, 2].log1p(),
            hv.sum(1).float().log1p(),
            feed[:, 3].log1p(),
            recent_count.float().log1p(),
            feed[:, 4],
            uv.float(),
            feed[:, 5],
            feed[:, 6],
            feed[:, 7],
        ],
        dim=-1,
    )
    candidate_available = b["candidate_mask"][..., None].expand_as(continuous).clone()
    candidate_available[..., 10:12] &= pair[..., None]
    candidate_available[..., 12] &= recent_valid
    candidate_available[..., 13] &= b["candidate_category"] > 0
    candidate_available[..., 14] &= (b["candidate_category"] > 0) & (
        feed[:, None, 2] > 0
    )
    candidate_available[..., 15] &= flags[..., 0].bool()
    shared_available = torch.ones_like(shared[:, :7], dtype=torch.bool)
    shared_available[:, 6] = feed[:, 3] > 0
    evidence = torch.stack(
        [
            cosine,
            logdot,
            recent,
            pair.float(),
            recent_valid.float(),
            recent_count[:, None].expand_as(cosine).float().log1p(),
        ],
        dim=-1,
    )
    b.update(
        candidate_vector=candidate,
        history_vector=history,
        user_vector=user,
        candidate_valid=cv,
        history_valid=hv,
        user_valid=uv,
        pair_valid=pair,
        candidate_numeric=candidate_numeric,
        shared_numeric=shared,
        candidate_available=candidate_available,
        shared_available=shared_available,
        evidence=evidence,
        candidate_norm=cn,
        history_norm=hn,
        user_norm=un,
        candidate_global_cosine=cosine_summary(candidate, history, cv, hv),
        history_prefix_repeat=prefix_address_repeat(
            b["history_index"], b["history_mask"]
        ),
    )
    return b
