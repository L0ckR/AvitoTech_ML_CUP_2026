"""Fit a shared latent intent for the set of positive candidates in each slate."""
import argparse
import itertools
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
from scipy.special import ndtri
import torch
from torch import nn
from torch.nn import functional as F

from experiments.neural_fulltrain_20261117.compare import KEYS, digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.retrieval.measure import FIT_END, R02, TUNE_END, load_scores

CACHE = Path('/tmp/avito-observation-neural-039')
SID = Path('solution/sid-next-item-20261118/per_feed.parquet')
P_CUTOFF = 1789603200
SEED = 666
BATCH = 32
EXPERTS = 4
MODES = ('marginal', 'shared')
COUNT_CAP = 5


class Slates:
    def __init__(self, frame, hidden, matrix_indices, offset):
        self.frame = frame
        self.hidden = hidden
        self.matrix_indices = matrix_indices
        self.offset = offset
        f = frame['feed_id'].to_numpy()
        self.starts = np.r_[0, 1 + np.flatnonzero(np.diff(f))]
        self.sizes = np.diff(np.r_[self.starts, len(f)])
        self.targets = frame['target'].to_numpy()
        self.m = np.add.reduceat(self.targets, self.starts)
        self.users = frame['user_id'].to_numpy()[self.starts]
        self.times = frame['timestamp'].to_numpy()[self.starts]
        if (len(self.starts) != len(np.unique(f)) or not np.isin(self.targets, (0, 1)).all()
                or self.m.min() < 1 or len(matrix_indices) != len(frame) or len(offset) != len(frame)):
            raise ValueError('Bad candidate cache mapping, feed framing, or binary labels')

    def plan(self, indices, rng, sort_cardinality=True):
        order = rng.permutation(indices)
        key = self.sizes[order] // 24
        if sort_cardinality:
            # Avoid repeating an extreme-cardinality dynamic program over many singleton feeds.
            key = key + 64 * np.floor(np.log2(np.minimum(self.m[order], self.sizes[order] - self.m[order]).clip(1))).astype(int)
        order = order[np.argsort(key, kind='stable')]
        packed = np.array_split(order, 1 + np.flatnonzero(np.diff(np.sort(key))))
        groups = [g[i:i+BATCH] for g in packed for i in range(0, len(g), BATCH)]
        return [groups[k] for k in rng.permutation(len(groups))]

    def get(self, indices, mean, scale):
        n = self.sizes[indices]
        sequence = np.arange(n.max())
        keep = sequence[None, :] < n[:, None]
        rows = self.starts[indices, None] + np.minimum(sequence[None, :], n[:, None] - 1)
        x = (self.hidden[self.matrix_indices[rows]] - mean) / scale
        x = x.clip(-8, 8)
        return (torch.from_numpy(x), torch.from_numpy(self.offset[rows]),
                torch.from_numpy(self.targets[rows] > 0), torch.from_numpy(keep), rows[keep])


def read_cache(name):
    frame = pl.read_parquet(CACHE / f'{name}.parquet')
    hidden = np.load(CACHE / f'{name}.npy', mmap_mode='r')
    if hidden.shape != (len(frame), 128) or hidden.dtype != np.float32:
        raise ValueError('Unexpected artifact shape')
    return frame, hidden


def prepare():
    cache_metadata = json.loads((CACHE / 'manifest.json').read_text())
    if cache_metadata['anchor_sha256'] != digest(R02 / 'seed-666/pretrained.pt'):
        raise ValueError('Frozen hidden vectors must come from the pinned production anchor')
    frame, hidden = read_cache('validation')
    frame = frame.with_row_index('row').with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    fit, held = frame.filter(pl.col('timestamp') <= FIT_END), frame.filter(pl.col('timestamp') > FIT_END)
    users_r = np.unique(frame['user_id'].to_numpy())
    prepared = []
    for current, fits in ((fit, True), (held, False)):
        f, i = [current[k].to_numpy() for k in KEYS]
        original = load_scores(current, fits)
        rank = ordinal(f, i, np.mean([ordinal(f, i, col) for col in original.T], axis=0, dtype=np.float64))
        width = np.unique(f, return_counts=True)[1]
        offset = (.75 * ndtri((rank - .5) / np.repeat(width, width))).astype(np.float32)
        prepared.append(Slates(current, hidden, current['row'].to_numpy(), offset))
    r_fit, r_held = prepared
    r_indices = np.flatnonzero((r_fit.users <= 0) | ~np.isin(r_fit.users, r_held.users))
    if (len(r_fit.starts), len(r_indices), len(r_held.starts)) != (7543, 7533, 6880):
        raise ValueError('Wrong official randomized folds')
    ref = pl.read_parquet(R02 / 'ensemble-validation.parquet').sort(KEYS)
    if not ref.select(*KEYS, 'target').equals(held.select(*KEYS, 'target')) or len(ref) != 662210:
        raise ValueError('Mismatch to exact official held candidate labels or keys')
    np.testing.assert_array_equal(ref['score'], ordinal(*[held[k].to_numpy() for k in KEYS], r_held.offset))
    bounds = json.loads((R02 / 'seed-666/run.json').read_text())['pretraining']
    if bounds['position_bias_used_at_inference']:
        raise ValueError('Unexpected archived position state')
    def production(part):
        rows, values = read_cache(f'production-{part}')
        pos = np.searchsorted(bounds['position_upper_bounds'], rows['pos'].to_numpy(), side='left')
        intercept = rows['raw'].to_numpy() + np.asarray(bounds['position_bias'], dtype=np.float32)[pos]
        return Slates(rows, values, np.arange(len(rows)), intercept)
    p_fit = [production(i) for i in range(3)]
    p_indices = [np.flatnonzero((d.times < P_CUTOFF) & ((d.users <= 0) | ~np.isin(d.users, users_r[users_r > 0]))) for d in p_fit]
    hold = production(3)
    used_p_users = np.unique(np.concatenate([d.users[ix] for d, ix in zip(p_fit, p_indices, strict=True) if len(ix)]))
    held_idx = np.flatnonzero((hold.times >= P_CUTOFF) & ((hold.users <= 0) |
                         (~np.isin(hold.users, used_p_users[used_p_users > 0]) & ~np.isin(hold.users, users_r[users_r > 0]))))
    if not len(held_idx) or max(hold.times[held_idx]) >= r_fit.times.min():
        raise ValueError('Wrong production hold')
    fit_rows = [d.hidden[np.concatenate([np.arange(d.starts[i], d.starts[i] + d.sizes[i]) for i in ids])]
                for d, ids in zip(p_fit, p_indices, strict=True)]
    train_hidden = np.concatenate(fit_rows)
    mean = train_hidden.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(train_hidden.std(0, dtype=np.float64), 1e-5).astype(np.float32)
    return r_fit, r_indices, r_held, ref, p_fit, p_indices, hold, held_idx, mean, scale


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(128, 64), nn.LayerNorm(64), nn.GELU())
        self.head = nn.Linear(64, EXPERTS)
        self.gate = nn.Linear(64, EXPERTS)
        nn.init.normal_(self.head.weight, std=.025)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, inputs, offset, valid):
        values = self.body(inputs)
        encoded = (values * valid[..., None]).sum(1) / valid.sum(1, keepdims=True)
        g = self.gate(encoded).log_softmax(dim=1)
        logits = self.head(values).transpose(1, 2) + offset[:, None, :]
        logits = logits.masked_fill(~valid[:, None, :], -1e5)
        p = logits.log_softmax(dim=-1)
        marginal = torch.logsumexp(g[..., None] + p, dim=1)
        return logits, g, marginal


def log_subset(logits, positive, valid):
    """Log probability of an unordered positive subset at a known cardinality."""
    m = positive.sum(-1)
    n = valid.sum(-1)
    use_complement = m > n - m
    k = torch.minimum(m, n - m)
    desired = torch.where(use_complement[:, None], valid & ~positive, positive)
    scores = torch.where(use_complement[:, None, None], -logits, logits)
    scores = scores.masked_fill(~valid[:, None, :], -1e5)
    peak = scores.amax(-1, keepdims=True).detach()
    centered = (scores - peak).masked_fill(~valid[:, None, :], -1e5)
    table = [torch.zeros_like(centered[..., 0])]
    prefix = torch.logcumsumexp(centered, dim=-1)
    table.append(prefix[..., -1])
    for _ in range(2, int(k.max()) + 1):
        prefix = torch.logcumsumexp(centered + F.pad(prefix[..., :-1], (1, 0), value=-1e5), dim=-1)
        table.append(prefix[..., -1])
    cells = torch.stack(table, dim=-1)
    partition = cells.gather(-1, k[:, None, None].expand(-1, logits.shape[1], 1)).squeeze(-1)
    observed = centered.masked_fill(~desired[:, None, :], 0).sum(-1)
    return observed - partition


def distributions(outputs, targets, valid, mode):
    logits, gate, marginal = outputs
    if mode == 'shared':
        return torch.logsumexp(gate + log_subset(logits, targets, valid), dim=-1)
    return log_subset(marginal[:, None, :], targets, valid).squeeze(1)


def audit():
    generator = torch.Generator().manual_seed(SEED)
    raw = torch.randn((5, EXPERTS, 5), dtype=torch.float64, generator=generator, requires_grad=True)
    gates = torch.randn((5, EXPERTS), dtype=torch.float64, generator=generator).log_softmax(dim=-1)
    valid = torch.arange(5) < torch.tensor([5, 4, 5, 5, 3])[:, None]
    y = valid & (torch.arange(5) < torch.tensor([1, 1, 2, 4, 3])[:, None])
    brute = torch.empty_like(raw[..., 0])
    for i, (k, n) in enumerate(zip(y.sum(-1).tolist(), valid.sum(-1).tolist(), strict=True)):
        terms = torch.stack([raw[i, :, list(c)].sum(-1) for c in itertools.combinations(range(n), k)], dim=-1)
        brute[i] = terms[..., 0] - terms.logsumexp(-1)
    exact = log_subset(raw, y, valid)
    torch.testing.assert_close(exact, brute, rtol=0, atol=1e-10)
    grad, = torch.autograd.grad(exact.sum(), raw, retain_graph=True)
    brute_grad, = torch.autograd.grad(brute.sum(), raw)
    torch.testing.assert_close(grad, brute_grad, rtol=0, atol=1e-10)
    marginal = torch.logsumexp(gates[..., None] + raw.masked_fill(~valid[:, None, :], -1e5).log_softmax(-1), dim=1)
    p = [distributions((raw, gates, marginal), y, valid, name) for name in MODES]
    torch.testing.assert_close(p[0][:2], p[1][:2], rtol=0, atol=1e-10)
    exact_marginals = [inclusion(raw, valid, k) for k in range(1, 4)]
    brute_marginals = []
    for k in range(1, 4):
        expected = torch.zeros_like(raw)
        for i, n in enumerate(valid.sum(-1).tolist()):
            sets = list(itertools.combinations(range(n), k))
            logs = torch.stack([raw[i, :, list(c)].sum(-1) for c in sets], dim=-1)
            for cells, probability in zip(sets, logs.softmax(-1).unbind(-1), strict=True):
                expected[i, :, list(cells)] += probability[:, None]
        brute_marginals.append(expected)
    for actual, expected in zip(exact_marginals, brute_marginals, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
    return {'max_loglike_error': float((exact - brute).detach().abs().max()),
            'max_grad_error': float((grad - brute_grad).abs().max()),
            'max_inclusion_error': float(max((a-e).detach().abs().max() for a,e in zip(exact_marginals, brute_marginals, strict=True))),
            'max_singleton_arm_difference': float((p[0][:2] - p[1][:2]).detach().abs().max())}


def inclusion(scores, valid, size):
    """Exact inclusion of each item in a fixed-size product-weight subset."""
    raw = scores.masked_fill(~valid[:, None, :], -1e5)
    raw = (raw - raw.amax(-1, keepdims=True)).masked_fill(~valid[:, None, :], -1e5)

    def prefixes(x):
        values = [torch.zeros_like(x)]
        for w in range(1, size + 1):
            predecessor = F.pad(values[-1][..., :-1], (1, 0), value=0 if w == 1 else -1e5)
            values.append(torch.logcumsumexp(x + predecessor, dim=-1))
        return values

    left = prefixes(raw)
    right = [v.flip((-1,)) for v in prefixes(raw.flip((-1,)))]
    excluding = torch.stack([
        F.pad(left[k][..., :-1], (1, 0), value=0 if k == 0 else -1e5)
        + F.pad(right[size - 1 - k][..., 1:], (0, 1), value=0 if k == size - 1 else -1e5)
        for k in range(size)
    ]).logsumexp(0)
    result = (raw + excluding - left[size][..., -1:]).clamp(max=0).exp()
    result = torch.where((valid.sum(-1) <= size)[:, None, None], 1., result)
    return result.masked_fill(~valid[:, None, :], 0)


def count_distribution(data, indices):
    widths = np.searchsorted([50, 119], data.sizes[indices], side='left')
    m = data.m[indices]
    prior = []
    tail = []
    for w in range(3):
        size = m[widths == w]
        prior.append(np.bincount(size.clip(max=COUNT_CAP), minlength=COUNT_CAP + 1)[1:] / len(size))
        tail.append(float(np.mean(size > COUNT_CAP)))
    return np.asarray(prior, dtype=np.float32), tail


def expected_gain(outputs, valid, counts, mode):
    logits, gate, marginal = outputs
    sizes = valid.sum(-1)
    bucket = torch.bucketize(sizes, torch.tensor([50, 119]))
    prior = torch.from_numpy(counts)[bucket]
    discounts = torch.arange(2., COUNT_CAP + 2.).log2().reciprocal().cumsum(0)
    expected = torch.zeros_like(marginal)
    for m in range(1, COUNT_CAP + 1):
        probability = inclusion(logits if mode == 'shared' else marginal[:, None, :], valid, m)
        p = (probability * gate.exp()[..., None]).sum(1) if mode == 'shared' else probability[:, 0]
        weight = prior[:, m-1] / discounts[sizes.clamp(max=m)-1]
        expected = expected + weight[:, None] * p
    return expected


def fit(model, datasets, plans, mean, scale, mode, stage):
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    stats = []
    for epoch, plan in enumerate(plans, 1):
        losses, counts = [], []
        for part, group in plan:
            x, offset, y, valid, _ = datasets[part].get(group, mean, scale)
            outputs = model(x, offset, valid)
            score = distributions(outputs, y & valid, valid, mode)
            loss = -(score / (y & valid).sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
            counts.append(len(group))
        stats.append({'epoch': epoch, 'updates': len(counts), 'feeds': sum(counts), 'mean_loss': float(np.average(losses, weights=counts))})
        print(json.dumps({'mode': mode, 'stage': stage, **stats[-1]}), flush=True)
    return stats


@torch.no_grad()
def predict(model, data, chosen, mean, scale, count_prior=None, mode=None):
    score = np.full(len(data.frame), np.nan, dtype=np.float32)
    expected = score.copy() if count_prior is not None else None
    stable_plan = data.plan(chosen, np.random.default_rng(42), sort_cardinality=False)
    separation, entropy = [], []
    for indices in stable_plan:
        x, offset, _, valid, positions = data.get(indices, mean, scale)
        outputs = model(x, offset, valid)
        logits, gate, marginal = outputs
        score[positions] = marginal[valid].numpy()
        separation.extend(logits.log_softmax(-1).std(1, unbiased=False)[valid].numpy())
        entropy.extend((-gate.exp() * gate).sum(1).numpy())
        if expected is not None:
            expected[positions] = expected_gain(outputs, valid, count_prior, mode)[valid].numpy()
    if np.isfinite(score).sum() != data.sizes[chosen].sum():
        raise ValueError('Missing or extra predictions')
    report = {'average_expert_log_probability_sd': float(np.mean(separation)), 'average_gate_entropy': float(np.mean(entropy))}
    if expected is not None and np.isfinite(expected).sum() != np.isfinite(score).sum():
        raise ValueError('Missing or extra expected-gain predictions')
    return score, expected, report


@torch.no_grad()
def validate_loss(model, data, chosen, mean, scale):
    losses = {mode: np.full(len(data.starts), np.nan) for mode in MODES}
    for indices in data.plan(chosen, np.random.default_rng(42)):
        x, offset, y, valid, _ = data.get(indices, mean, scale)
        outputs = model(x, offset, valid)
        for policy in MODES:
            targets = y & valid
            result = -distributions(outputs, targets, valid, policy) / targets.sum(1)
            losses[policy][indices] = result.numpy()
    multiple = data.m[chosen] > 1
    single, multi = chosen[~multiple], chosen[multiple]
    summary = {'multi_positive_feeds': len(multi),
               'loss_by_objective_multiple': {k: float(v[multi].mean()) for k,v in losses.items()},
               'loss_by_objective_singleton': {k: float(v[single].mean()) for k,v in losses.items()}}
    return losses, summary


def make_plans(datasets, memberships, seed):
    rng = np.random.default_rng(seed)
    plans = []
    for _ in range(2):
        plan = [(part, batch) for part, (d, use) in enumerate(zip(datasets, memberships, strict=True)) for batch in d.plan(use, rng)]
        plans.append([plan[i] for i in rng.permutation(len(plan))])
    return plans


def assess(data, reference, outcomes):
    f, i, target = [data.frame[k].to_numpy() for k in (*KEYS, 'target')]
    fids = f[data.starts]
    base = reference['score'].to_numpy()
    get_ndcg = lambda s: per_feed_ndcg(f, target, s)[1]
    ndcg = {'r02': get_ndcg(base)}
    sid = pl.read_parquet(SID).join(pl.DataFrame({'feed_id': fids}), on='feed_id', how='semi').sort('feed_id')
    np.testing.assert_array_equal(sid['feed_id'], fids)
    np.testing.assert_allclose(sid['r02'], ndcg['r02'], atol=1e-12, rtol=0)
    gate = (data.sizes >= 51) & (data.sizes <= 119)
    ndcg['sid'] = np.where(gate, sid['deployment_behavioral'].to_numpy(), ndcg['r02'])
    for name, s in outcomes.items():
        rank = ordinal(f, i, s)
        ndcg[name] = get_ndcg(rank)
        ndcg[f'{name}_sid'] = np.where(gate, ndcg['sid'], get_ndcg(ordinal(f, i, 3 * base + rank)))
    users = np.where(data.users > 0, data.users, -fids - 1)
    early = data.times <= TUNE_END
    if (int(early.sum()), int((~early).sum())) != (2069, 4811):
        raise ValueError('Unexpected official waves')
    pairs = [('shared', 'marginal'), ('shared', 'r02'), ('marginal', 'r02'),
             ('shared_sid', 'marginal_sid'), ('shared_sid', 'sid'), ('marginal_sid', 'sid')]
    if 'shared_expected' in ndcg:
        pairs.extend([('shared_expected', 'marginal_expected'), ('shared_expected', 'shared'),
                      ('shared_expected', 'r02'), ('shared_expected_sid', 'sid'),
                      ('shared_expected_sid', 'marginal_expected_sid')])
    return {name: {'ndcg': {model: float(v[use].mean()) for model, v in ndcg.items()},
                   'comparisons': {f'{a}_vs_{b}': paired_bootstrap((ndcg[a] - ndcg[b])[use], users[use]) for a,b in pairs}}
            for name, use in [('early', early), ('late', ~early), ('early_multi', early & (data.m > 1)),
                              ('late_multi', ~early & (data.m > 1)), ('early_single', early & (data.m == 1)),
                              ('late_single', ~early & (data.m == 1))]}


def paired_loss(data, indices, by_arm):
    multiple = indices[data.m[indices] > 1]
    fids = data.frame['feed_id'].to_numpy()[data.starts][multiple]
    u = data.users[multiple].astype(np.int64)
    users = np.where(u > 0, u, -1 - fids)
    comparisons = {}
    for policy in MODES:
        base, treatment = (by_arm[a][policy][multiple] for a in MODES)
        result = paired_bootstrap(treatment - base, users)
        comparisons[f'loss_measure_{policy}'] = {
            'shared_model_minus_matched_control': result['delta_ndcg'], 'ci95': result['ci95'],
            'multi_positive_feeds': len(multiple), 'user_clusters': result['user_clusters'],
        }
    return comparisons


def main(path, marginalize_count):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    started = time.monotonic()
    audited = audit()
    r_fit, r_indices, held, ref, p_fit, p_indices, p_held, p_test, mean, scale = prepare()
    p_plan, r_plan = make_plans(p_fit, p_indices, SEED), make_plans([r_fit], [r_indices], SEED + 1)
    sizes = {'p_fit': sum(map(len, p_indices)), 'p_multi': sum(int((d.m[idx] > 1).sum()) for d, idx in zip(p_fit,p_indices,strict=True)),
             'p_held': len(p_test), 'r_fit': len(r_indices), 'r_multi': int((r_fit.m[r_indices] > 1).sum()), 'r_held': len(held.starts)}
    print(json.dumps({'preflight': audited, 'sizes': sizes}), flush=True)
    results, predictions, losses_p, losses_r = {}, {}, {}, {}
    prior, tail = count_distribution(r_fit, r_indices) if marginalize_count else (None, None)
    held_range = np.arange(len(held.starts))
    for mode in MODES:
        torch.manual_seed(SEED)
        model = Heads()
        p_train = fit(model, p_fit, p_plan, mean, scale, mode, 'production')
        _, _, p_input = predict(model, p_held, p_test, mean, scale)
        losses_p[mode], p_check = validate_loss(model, p_held, p_test, mean, scale)
        r_train = fit(model, [r_fit], r_plan, mean, scale, mode, 'randomized')
        predictions[mode], expected, r_input = predict(model, held, held_range, mean, scale, prior, mode)
        if expected is not None:
            predictions[f'{mode}_expected'] = expected
        losses_r[mode], r_check = validate_loss(model, held, held_range, mean, scale)
        results[mode] = {'parameters': sum(v.numel() for v in model.parameters()), 'production_train': p_train,
                         'production_held': p_check | p_input, 'randomized_train': r_train,
                         'randomized_held': r_check | r_input}
        print(json.dumps({'mode': mode, 'p_check': p_check, 'r_check': r_check}), flush=True)
    report = {'numerical': audited, 'sizes': sizes, 'arms': results, 'scores': assess(held, ref, predictions),
              'production_multi_positive_held_loss': paired_loss(p_held, p_test, losses_p),
              'randomized_multi_positive_held_loss': paired_loss(held, held_range, losses_r),
              'elapsed_seconds': time.monotonic() - started}
    if prior is not None:
        feed, item = [held.frame[k].to_numpy() for k in KEYS]
        report['followup_expected_gain'] = {'fit_prior_by_width_at_m1_to_m5plus': prior.tolist(), 'fit_mass_at_m_gt5': tail,
            'control_rank_preservation': float(np.mean(ordinal(feed, item, predictions['marginal_expected']) ==
                                                       ordinal(feed, item, predictions['marginal'])))}
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--output', type=Path, required=True)
    args.add_argument('--marginalize-count', action='store_true')
    opts = args.parse_args()
    main(opts.output, opts.marginalize_count)
