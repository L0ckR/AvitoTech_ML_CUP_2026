"""Pre-display features of actual feed competition. Inputs use GPUBlock order (newest history first)."""
import torch
import torch.nn.functional as F


NAMES = (
    "nearest_other_cosine", "nearest_other_cosine_z", "near90_fraction", "near95_log_count",
    "near98_fraction", "near95_user_cosine_advantage", "near95_f1_advantage",
    "near95_f4_advantage", "near95_recent_cosine_advantage", "same_category_near95_fraction",
    "win_fraction_8", "soft_competition_8", "near_best_fraction_8",
    "win_fraction_32", "soft_competition_32", "near_best_fraction_32",
    "win_fraction_all", "soft_competition_all", "near_best_fraction_all",
    "recent_minus_prior_category_share", "recent_minus_prior_similarity",
    "recent_category_share_z", "win_fraction_32_z", "recent_minus_older_soft_competition",
)
DIM = len(NAMES)


def _within_feed_z(value, mask):
    """Population z within valid candidates, with an exact zero for empty or constant groups."""
    denom = mask.sum(1, keepdim=True).clamp_min(1)
    mean = (value * mask).sum(1, keepdim=True) / denom
    centered = (value - mean) * mask
    variance = centered.square().sum(1, keepdim=True) / denom
    return torch.where(variance > 1e-9, centered * variance.clamp_min(1e-9).rsqrt(), 0.).clamp(-5, 5)


def _masked_max(values, observed):
    high = values.masked_fill(~observed, -2.).amax(-1)
    return torch.where(observed.any(-1), high, 0.)


def _history(batch, cosine, candidate_valid, history_valid, shape):
    """An event's hard winner credit is split among every tied candidate."""
    zero = cosine.new_zeros(shape, dtype=torch.float32)
    if not cosine.shape[-1]:
        return [zero] * 14, zero
    cat = batch["cat"]
    hcat = batch["hcat"]
    known_history_category = ~batch["hpad"] & (hcat >= 0)
    known_category = ~batch["pad"] & (cat >= 0)
    same = (cat[:, :, None] == hcat[:, None, :]) & known_history_category[:, None, :] & known_category[:, :, None]

    def category_share(start, stop):
        count = known_history_category[:, None, start:stop].sum(-1)
        return same[:, :, start:stop].sum(-1) / count.clamp_min(1), count > 0

    recent_cat, recent_cat_valid = category_share(0, 8)
    prior_cat, prior_cat_valid = category_share(8, 32)
    cat_shift = (recent_cat-prior_cat) * (recent_cat_valid & prior_cat_valid)

    valid = candidate_valid[:, :, None] & history_valid[:, None, :]
    cs = cosine.float().clamp(-1., 1.).masked_fill(~valid, -2.)
    best = cs.amax(1, keepdim=True)
    winners = valid & (cs == best)
    hard = winners.float() / winners.sum(1, keepdim=True).clamp_min(1)
    gap = cs - best
    near = valid & (gap >= -.03)
    evidence = (12. * gap).exp() * valid
    soft = evidence / evidence.sum(1, keepdim=True).clamp_min(1.)
    n = candidate_valid.sum(1, keepdim=True)

    competition = []
    for stop in (8, 32, None):
        count = history_valid[:, None, :stop].sum(-1).clamp_min(1)
        win = hard[:, :, :stop].sum(-1) / count
        attention = torch.log1p(n * soft[:, :, :stop].sum(-1) / count)
        share = near[:, :, :stop].sum(-1) / count
        competition.extend((win, attention, share))

    h = cs.shape[-1]
    recent_max = _masked_max(cs[:, :, :8], valid[:, :, :8])
    if h > 8:
        prior_max = _masked_max(cs[:, :, 8:32], valid[:, :, 8:32])
        both = history_valid[:, :8].any(1) & history_valid[:, 8:32].any(1)
        sim_shift = (recent_max-prior_max) * both[:, None] * candidate_valid
    else:
        sim_shift = zero
    old_count = history_valid[:, None, 32:].sum(-1)
    old_attention = torch.log1p(n * soft[:, :, 32:].sum(-1) / old_count.clamp_min(1))
    soft_shift = (competition[1] - old_attention) * (old_count > 0) * history_valid[:, None, :8].any(-1)
    competition.extend((
        cat_shift, sim_shift, _within_feed_z(recent_cat, known_category & recent_cat_valid),
        _within_feed_z(competition[3], candidate_valid), soft_shift,
    ))
    return competition, recent_max


@torch.no_grad()
def dense_extra(batch, candidate_unit, history_unit, cosine):
    """Return [B, N, 24] float32 features on-device; source position, IDs and labels are unused.

    candidate_unit and history_unit are length-one raw listing vectors (zero when absent).
    cosine is their raw pairwise cosine [B, N, H]. History and its codes run newest first.
    Subtracting the current item from the neighbour pool is by slot. Equal vectors belonging
    to separate candidates remain visible peers, as do tied competitors for a history event.
    """
    pad = batch["pad"]
    idx, hidx = batch["idx"], batch["hidx"]
    candidate_valid = (~pad) & (idx >= 0) & (candidate_unit.abs().amax(-1) > 0)
    history_valid = (~batch["hpad"]) & (hidx >= 0) & (history_unit.abs().amax(-1) > 0)
    hcols, recent = _history(batch, cosine, candidate_valid, history_valid, pad.shape)
    # A FP32 matmul avoids BF16 rounding a nearly-identical pair onto the 0.95/0.98 boundaries.
    with torch.autocast(device_type=candidate_unit.device.type, enabled=False):
        cu = candidate_unit.float()
        peer_cos = torch.bmm(cu, cu.transpose(1, 2)).clamp_(-1., 1.)
        width = cu.shape[1]
        peer = candidate_valid[:, :, None] & candidate_valid[:, None, :]
        peer = peer & ~torch.eye(width, dtype=torch.bool, device=cu.device)[None, :, :]
        peer_cos.masked_fill_(~peer, -2.)
        count = peer.sum(-1)
        nearest = torch.where(count > 0, peer_cos.amax(-1), 0.)
        near95 = peer_cos >= .95
        n95 = near95.sum(-1)
        frac90 = (peer_cos >= .90).sum(-1) / count.clamp_min(1)
        frac98 = (peer_cos >= .98).sum(-1) / count.clamp_min(1)
        user = F.normalize(batch["user"].float(), dim=-1, eps=1e-8)
        user_cos = (cu * user[:, None, :]).sum(-1)
        x = batch["x"]
        quality = torch.stack((user_cos, x[:, :, 0].float(), x[:, :, 3].float(), recent), dim=-1)
        neighbour_means = torch.bmm(near95.float(), quality) / n95[:, :, None].clamp_min(1)
        advantages = torch.where(n95[:, :, None] > 0, quality-neighbour_means, 0.)
        cat = batch["cat"]
        same = peer & (cat[:, :, None] == cat[:, None, :]) & (cat[:, :, None] >= 0)
        same_frac = (same & near95).sum(-1) / same.sum(-1).clamp_min(1)

    cols = [nearest, _within_feed_z(nearest, count > 0), frac90, torch.log1p(n95.float()), frac98,
            *advantages.unbind(-1), same_frac, *hcols]
    return torch.stack(cols, dim=-1).masked_fill(pad[:, :, None], 0.)
