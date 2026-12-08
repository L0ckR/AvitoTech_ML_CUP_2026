"""Compare a learned, user-conditioned elliptical item metric with a matched dual tower."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from experiments.neural_fulltrain_20261117.compare import KEYS
from experiments.target_039.observation_model.neural_cache import SOURCE
from experiments.target_039.terminal_mask.measure import ABSOLUTE_BOUNDS, ANCHOR, FEATURES, VAL, evaluate
from neural_data import FeedData
from neural_model import ranking_loss
from neural_train import FIT_END, TUNE_END

SEED = 666
BATCH_SIZE = 64
HISTORY_LIMIT = 128
HISTORY_WINDOWS = ((0, 8), (8, 32), (32, 128))
SHARDS = (2, 21, 79, 99, 118, 126, 188, 191, 194, 222, 256, 306, 455, 496, 509, 510)
ARMS = ('monotone', 'elliptical')
CONTEXT = 128 * (1 + 2 * len(HISTORY_WINDOWS)) + len(HISTORY_WINDOWS)
LATENT = 48


def array_unit(values):
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)


def make_context(data):
    state = np.zeros((len(data), CONTEXT), dtype=np.float32)
    state[:, :128] = array_unit(data.users.numpy()) * np.sqrt(128)
    items = data.history_items.numpy()
    for row, (first, last) in enumerate(zip(data.history_offsets[:-1], data.history_offsets[1:], strict=True)):
        history = items[first:last].astype(np.float32)
        vectors = array_unit(history) * np.sqrt(128)
        for block, (start, stop) in enumerate(HISTORY_WINDOWS):
            ev = vectors[start:stop]
            v = ev[np.any(ev != 0, axis=1)]
            if len(v):
                column = 128 * (1 + 2 * block)
                state[row, column:column+128] = v.mean(0)
                state[row, column+128:column+256] = v.std(0)
                state[row, -len(HISTORY_WINDOWS) + block] = np.log1p(len(v)) / np.log1p(stop-start)
    return torch.from_numpy(state)


class Data:
    def __init__(self, source):
        self.source = source
        self.users = make_context(source)
        self.sizes = np.diff(source.offsets)

    def batch(self, indices):
        width = self.sizes[indices]
        k = np.arange(width.max())[None, :]
        valid = k < width[:, None]
        row = self.source.offsets[indices, None] + np.minimum(k, width[:, None] - 1)
        rows = torch.from_numpy(row)
        opts = self.source.normalization
        features = ((self.source.features[rows] - opts[0]) / opts[1]).clamp(-10, 10)
        return {'features': features, 'embedding': self.source.items[rows], 'category': self.source.category[rows],
                'labels': self.source.targets[rows], 'context': self.users[indices], 'valid': torch.from_numpy(valid),
                'position': self.source.positions[rows] if self.source.positions is not None else None}, row[valid]

    def batches(self, indices, rng):
        order = rng.permutation(indices)
        sizes = self.sizes[order] // 16
        order = order[np.argsort(sizes, kind='stable')]
        pieces = np.array_split(order, np.arange(BATCH_SIZE, len(order), BATCH_SIZE))
        return [pieces[i] for i in rng.permutation(len(pieces))]


def load_production(feature_names, excluded_users):
    files = sorted(p for p in (SOURCE / 'impressions').glob('part-*.parquet') if int(p.name.split('-')[1]) in SHARDS)
    if tuple(int(p.name.split('-')[1]) for p in files) != SHARDS:
        raise ValueError('Expected 16 verified source shards')
    data = []
    with TemporaryDirectory(prefix='avito-ellipse-', dir=Path(__file__).parent) as temp:
        for path in files:
            choice = (pl.scan_parquet(path).filter((pl.col('user_id') <= 0) | ~pl.col('user_id').is_in(excluded_users.implode()))
                      .sort(pl.col('feed_id').hash(seed=SEED), 'feed_id').head(512).collect())
            if len(choice) != 512:
                raise ValueError('Missing source rows')
            chosen = Path(temp) / 'source.parquet'
            choice.write_parquet(chosen)
            feats = (pl.scan_parquet(FEATURES.parent / 'train' / path.name)
                     .join(choice.select('feed_id').lazy(), on='feed_id', how='semi').collect())
            source = FeedData(SOURCE, features=feats, feature_names=feature_names, files=[chosen], history_limit=HISTORY_LIMIT)
            data.append(Data(source))
            chosen.unlink()
    ids = np.concatenate([d.source.feeds['feed_id'].to_numpy() for d in data])
    if len(ids) != 8192 or len(np.unique(ids)) != len(ids):
        raise ValueError('Unexpected unique production fit coverage')
    return data, [file.name for file in files]


class Tower(nn.Module):
    def __init__(self, feature_count, geometry):
        super().__init__()
        self.geometry = geometry
        self.user = nn.Sequential(nn.Linear(CONTEXT, 96), nn.LayerNorm(96), nn.GELU())
        self.mean = nn.Linear(96, LATENT)
        self.precision = nn.Linear(96, LATENT)
        nn.init.zeros_(self.precision.weight)
        nn.init.zeros_(self.precision.bias)
        self.categories = nn.Embedding(128, 16, padding_idx=0)
        self.item = nn.Sequential(nn.Linear(129 + feature_count + 16, 96), nn.LayerNorm(96), nn.GELU())
        self.project = nn.Linear(96, LATENT)
        self.static = nn.Linear(96, 1)
        self.numerics = nn.Linear(feature_count, 1)

    def forward(self, batch, diagnostics=False):
        raw = batch['embedding'].float()
        u = self.user(batch['context'])
        mu = self.mean(u).tanh()[:, None, :]
        coefficient = .5 * self.precision(u).tanh()[:, None, :]
        x = self.item(torch.cat((F.normalize(raw, dim=-1) * np.sqrt(128),
                                 torch.linalg.vector_norm(raw, dim=-1, keepdim=True).log1p() / 8,
                                 batch['features'], self.categories(batch['category'])), -1))
        y = F.normalize(self.project(x), dim=-1) * np.sqrt(LATENT)
        dot_terms = mu * y
        dynamic = dot_terms - .5 * (y.square() - 1) if self.geometry == 'elliptical' else y.tanh()
        delta = (dynamic * coefficient).sum(-1) / np.sqrt(LATENT)
        geom = dot_terms.sum(-1) / np.sqrt(LATENT) + delta
        score = geom + self.static(x).squeeze(-1) + self.numerics(batch['features']).squeeze(-1)
        score = score.masked_fill(~batch['valid'], 0)
        if diagnostics:
            return score, 1 + coefficient[:, 0], delta, mu[:, 0], y
        return score


def state_hash(model):
    h = hashlib.sha256()
    for value in model.state_dict().values():
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def assess_math(models, data, fit):
    indices = fit[np.argsort(data.sizes[fit])[-12:]]
    batch, _ = data.batch(indices)
    audited = {}
    with torch.no_grad():
        torch.testing.assert_close(models['monotone'](batch), models['elliptical'](batch), rtol=0, atol=0)
    reverse = torch.arange(batch['valid'].shape[1] - 1, -1, -1)
    cols = {'features', 'embedding', 'category', 'labels', 'valid'}
    permutation = {name: value[:, reverse] if name in cols else value for name,value in batch.items()}
    empty_history = {**batch, 'context': batch['context'].clone()}
    empty_history['context'][:, 128:] = 0
    padded_features = {**batch, 'features': batch['features'].clone()}
    padded_features['features'][~batch['valid']] = 7
    variant = np.random.default_rng(SEED).normal(size=(1,LATENT)).astype(np.float32)
    for name, model in models.items():
        output = model(batch)
        loss = ranking_loss(output,batch['labels'],~batch['valid'],'listnet')
        grad = torch.autograd.grad(loss,model.precision.weight)[0]
        if not torch.isfinite(grad).all() or torch.linalg.vector_norm(grad)==0:
            raise ValueError(f'No learning signal for individualized precision in {name}')
        with torch.inference_mode():
            perm = model(permutation)[:,reverse]
            pad = model(padded_features)
            cold = model(empty_history)
            torch.testing.assert_close(output,perm,rtol=0,atol=5e-6)
            torch.testing.assert_close(output,pad,rtol=0,atol=5e-6)
            if not torch.isfinite(cold).all():
                raise ValueError('Invalid score on cold history')
        audited[name] = {'gradient_norm': float(torch.linalg.vector_norm(grad)),
                         'permutation_error': float((output-perm).detach().abs().max()),
                         'padding_error': float((output-pad).detach().abs().max())}
    m = Tower(batch['features'].shape[-1], 'elliptical')
    m.load_state_dict(models['elliptical'].state_dict())
    with torch.no_grad():
        m.precision.bias.copy_(torch.from_numpy(variant[0]))
        _, precision, delta, mu, item = m(batch,diagnostics=True)
        ellipse = -.5 * (precision[:,None,:] * (item-mu[:,None,:]).square()).sum(-1) / np.sqrt(LATENT)
        implemented = (mu[:,None,:] * item).sum(-1) / np.sqrt(LATENT) + delta
        difference = (ellipse - ellipse[:, :1]) - (implemented - implemented[:, :1])
        assert difference[batch['valid']].abs().max() < 1e-5
        audited['gaussian_log_density_centered_max_error'] = float(difference[batch['valid']].abs().max())
    return {'initial_logits_equal': True, 'fixture_feeds': len(indices), 'gradient_and_parity': audited}


def plans(data, indices, epochs, seed):
    rng = np.random.default_rng(seed)
    schedule = []
    for _ in range(epochs):
        batches = [(part, b) for part, (d,inc) in enumerate(zip(data, indices, strict=True)) for b in d.batches(inc,rng)]
        schedule.append([batches[i] for i in rng.permutation(len(batches))])
    return schedule


def fit(model, data, schedule, production):
    rate = .001 if production else .0003
    groups = [{'params': model.parameters()}]
    position = nn.Parameter(torch.zeros(len(ABSOLUTE_BOUNDS) + 1)) if production else None
    if position is not None:
        groups.append({'params': [position], 'lr': .01, 'weight_decay': 0})
        bounds = torch.tensor(ABSOLUTE_BOUNDS)
    optimizer = torch.optim.AdamW(groups, lr=rate, weight_decay=.01)
    stats = []
    for epoch, plan in enumerate(schedule, 1):
        losses, totals = [], []
        for part, indices in plan:
            batch, _ = data[part].batch(indices)
            logits = model(batch)
            if position is not None:
                logits = logits + position[torch.bucketize(batch['position'].contiguous(), bounds)]
            loss = ranking_loss(logits,batch['labels'],~batch['valid'],'listnet')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            totals.append(len(indices))
        stats.append({'epoch': epoch, 'steps': len(losses), 'feeds': sum(totals), 'loss': float(np.average(losses, weights=totals))})
        print(json.dumps({'arm': model.geometry,'stage': 'P' if production else 'R', **stats[-1]}), flush=True)
    return stats


@torch.no_grad()
def predict(model, data, held):
    output = np.full(len(data.source.keys), np.nan, dtype=np.float32)
    moments = []
    for indices in data.batches(held, np.random.default_rng(SEED)):
        batch, positions = data.batch(indices)
        logits, p, delta, _, _ = model(batch,diagnostics=True)
        output[positions] = logits[batch['valid']].numpy()
        moments.append([len(indices), float(p.std(-1,unbiased=False).mean()), float(p.std(0,unbiased=False).mean()),
                        float(delta[batch['valid']].std(unbiased=False))])
    frame = data.source.keys.with_columns(pl.Series('target',data.source.targets.numpy(),dtype=pl.Int8),
                                          pl.Series('score',output)).filter(pl.col('score').is_finite()).sort(KEYS)
    if len(frame) != 662210:
        raise ValueError('Incomplete exact-key held output')
    stats = np.asarray(moments)
    return frame, dict(zip(('within_user_channel_precision_sd','across_user_precision_sd','dynamic_score_sd'),
                           np.average(stats[:,1:], weights=stats[:,0], axis=0).tolist(),strict=True))


def main(output):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    start = time.monotonic()
    meta = torch.load(ANCHOR, weights_only=True, map_location='cpu')
    # Only the list of columns is used. No trained weights or archived ranks enter either tower.
    features = [name for name in meta['feature_names'] if not name.startswith('item_')]
    del meta
    val = FeedData(VAL, features=FEATURES, feature_names=features, history_limit=HISTORY_LIMIT)
    timestamps = val.feeds['timestamp'].to_numpy()
    times_fit = np.flatnonzero(timestamps <= FIT_END)
    held = np.flatnonzero(timestamps > FIT_END)
    users = val.feeds['user_id'].to_numpy()
    r_fit = times_fit[(users[times_fit] <= 0) | ~np.isin(users[times_fit],users[held])]
    if (len(r_fit),int((timestamps[held] <= TUNE_END).sum()),int((timestamps[held] > TUNE_END).sum())) != (7533, 2069, 4811):
        raise ValueError('Unexpected official validation folds')
    normalization = val.fit_normalization(r_fit)
    randomized = Data(val)
    production, sources = load_production(features, pl.Series(np.unique(users[users > 0])))
    for d in production:
        d.source.set_normalization(normalization)
        if d.source.feeds['timestamp'].max() >= timestamps.min():
            raise ValueError('Production chronology changed')
    torch.manual_seed(SEED)
    original = Tower(len(features),'monotone')
    models = {name: Tower(len(features),name) for name in ARMS}
    for model in models.values():
        model.load_state_dict(original.state_dict(),strict=True)
    audit = assess_math(models,randomized,r_fit)
    for name, model in models.items():
        if state_hash(original)!=state_hash(model):
            raise ValueError(f'Initial weights changed in {name}')
    print(json.dumps({'p_feeds': sum(len(d.source) for d in production), 'r_feeds': len(r_fit), 'audit': audit}),flush=True)
    p_plan = plans(production,[np.arange(len(d.source)) for d in production],2,SEED)
    r_plan = plans([randomized],[r_fit],3,SEED+1)
    prediction, training = {}, {}
    for name, model in models.items():
        p_steps = fit(model,production,p_plan,production=True)
        r_steps = fit(model,[randomized],r_plan,production=False)
        prediction[name], info = predict(model,randomized,held)
        training[name] = {'P': p_steps, 'R': r_steps, 'weights_sha256': state_hash(model), 'held_geometry': info}
    comparisons = (
        ('elliptical','monotone'), ('elliptical','r02'), ('monotone','r02'),
        ('preserve_sid_elliptical','preserve_sid_monotone'), ('preserve_sid_elliptical','sid'), ('preserve_sid_monotone','sid'),
    )
    groups = val.feeds[held].with_columns(pl.Series('short',randomized.sizes[held] <= 50)).select('feed_id','short').sort('feed_id')
    report = {'training': training, 'parameters_per_arm': sum(x.numel() for x in original.parameters()),
              'initial_sha256': state_hash(original), 'source_files':sources, 'smoke':audit, 'native_feature_names':features,
              'evaluation':evaluate(val,prediction,comparisons,segments=groups),'elapsed_seconds':time.monotonic()-start}
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
