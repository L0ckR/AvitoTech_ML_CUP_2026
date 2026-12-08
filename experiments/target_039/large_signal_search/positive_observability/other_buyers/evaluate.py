"""Transfer the observation of a previously positive item between independent buyers."""
import argparse
import json
from pathlib import Path

import numpy as np

from ...catalog_comparisons.missing_history_context.direct.evaluate import GRID, fit_readout
from ...sequential_transducer.context_readout.fit import make_baseline
from ...sequential_transducer.data import ROOT
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, official_scorer
from ..data.stage import WORK

HERE = Path(__file__).resolve().parent
SHUFFLE_SEED = 4812


def read(folder, name):
    return np.load(folder / (name + '.npy'), mmap_mode='r')


def bank(label_root):
    manifest = json.loads((label_root / 'manifest.json').read_text())
    assert manifest['shards'] == 512
    rng = np.random.default_rng(SHUFFLE_SEED)
    records, vectors = [], []
    banned = np.unique(np.concatenate([read(p, 'uid') for section in ('val', 'test')
                                        for p in sorted((ROOT / section).glob('[0-9][0-9][0-9]'))]))
    earliest = min(int(read(p, 'timestamp').min()) for section in ('val', 'test')
                   for p in (ROOT / section).glob('[0-9][0-9][0-9]'))
    for number in range(512):
        part = f'{number:03d}'
        source, labels = ROOT / 'train' / part, label_root / part
        status = read(labels, 'status')
        rows = np.flatnonzero((status == 1) | (status == 2))
        if not len(rows):
            continue
        menu = np.searchsorted(read(source, 'offset')[1:], rows, side='right')
        user = read(source, 'uid')[menu]
        time = read(source, 'timestamp')[menu]
        ctx = read(labels, 'context')[menu]
        item, pos = read(source, 'iid')[rows], read(source, 'pos')[rows]
        assert (ctx[:, 6] == 1).all() and (time < ctx[:, 2]).all() and (ctx[:, 2] < earliest).all()
        assert (user > 0).all() and not np.isin(user, banned).any() and (item > 0).all()
        order = np.lexsort((item, pos, menu))
        men = menu[order]
        starts = np.flatnonzero(np.r_[True, men[1:] != men[:-1]])
        within = np.arange(len(men)) - np.repeat(starts, np.diff(np.r_[starts, len(men)]))
        block = np.flatnonzero(within % 4 == 0)
        sizes = np.diff(np.r_[block, len(men)])
        visible = (status[rows[order]] == 1).astype('i4')
        # Integer residual in twelfths for exact centering of blocks of size 1 through 4.
        residual = 12 * visible - np.repeat(12 * np.add.reduceat(visible, block) // sizes, sizes)
        shuffled = residual.copy()
        for j in block[np.add.reduceat(np.abs(residual), block) > 0]:
            last = min(j + 4, j + np.count_nonzero(men[j:j+4] == men[j]))
            shuffled[j:last] = rng.permutation(residual[j:last])
        assert (np.add.reduceat(residual, block) == 0).all() and (np.add.reduceat(shuffled, block) == 0).all()
        records.append(np.column_stack((item[order], user[order], time[order], ctx[order, 2],
                                        read(source, 'feed')[men], residual, shuffled)))
        vectors.append(read(source, 'user')[men])
    a, v = np.concatenate(records), np.concatenate(vectors)
    assert len(a) == sum(manifest['rows_by_status'][1:3])
    order = np.lexsort((a[:, 4], a[:, 2], a[:, 1], a[:, 0]))
    a, v = a[order], v[order]
    distinct = np.r_[True, (a[1:, :2] != a[:-1, :2]).any(axis=1)]
    a, v = a[distinct], unit(v[distinct])
    audit = dict(eligible_records=len(order), independent_votes=len(a), unique_items=len(np.unique(a[:, 0])),
                 mixed_votes=int(np.count_nonzero(a[:, 5])), changed_votes=int(np.count_nonzero(a[:, 5]-a[:, 6])),
                 last_observation=int(a[:, 3].max()), first_official=earliest)
    return a, v, audit


def unit(vector):
    v = vector.astype('f4')
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.)


def features(db, vectors):
    inputs, keys = [], []
    for folder in sorted((ROOT / 'val').glob('[0-9][0-9][0-9]')):
        menu = np.repeat(np.arange(len(read(folder, 'size'))), read(folder, 'size'))
        i = read(folder, 'iid')
        keys.append(np.column_stack((read(folder, 'feed')[menu], i)))
        x = np.zeros((len(i), 11), 'f4')
        lo, hi = np.searchsorted(db[:, 0], i), np.searchsorted(db[:, 0], i, side='right')
        supported = np.flatnonzero(hi > lo)
        for chunk in np.array_split(supported, max(1, len(supported) // 1024)):
            if not len(chunk):
                continue
            n = hi[chunk] - lo[chunk]
            starts = np.r_[0, np.cumsum(n[:-1])]
            rows = np.repeat(chunk, n)
            k = np.repeat(lo[chunk] - starts, n) + np.arange(n.sum())
            q = menu[rows]
            cosine = np.einsum('ij,ij->i', unit(read(folder, 'user')[q]), vectors[k])
            days = (read(folder, 'timestamp')[q].astype('f8') - db[k, 3]) / 86400
            assert (days > 0).all() and (db[k, 0] == i[rows]).all()
            mixed = db[k, 5] != 0
            recent = np.exp2(-days / 7)
            def total(z):
                return np.add.reduceat(z, starts)
            x[chunk, :5] = np.column_stack((np.log1p(n), total(cosine)/n,
                np.maximum.reduceat(cosine, starts), total(recent)/n, np.log1p(total(mixed.astype('i4')))))
            for j, column in ((5, 5), (8, 6)):
                z = db[k, column] / 12
                x[chunk, j:j+3] = np.column_stack((total(z), total(z*cosine), total(z*recent))) / np.sqrt(n[:, None])
        inputs.append(x)
    key, x = np.concatenate(keys), np.concatenate(inputs)
    order = np.lexsort((key[:, 1], key[:, 0]))
    return key[order], x[order]


def main(anchor16):
    db, vector, info = bank(WORK/'anchor16' if anchor16 else WORK)
    key, x = features(db, vector)
    d, base, fit, _ = make_baseline()
    f, i, y, t, cal = (d[k] for k in ('f','i','y','t','prior'))
    np.testing.assert_array_equal(key, np.column_stack((f,i)))
    assert np.isfinite(x).all()
    offset = base.astype('f8')
    frozen = {}
    def arm(name, v, prior):
        delta, fitinfo = fit_readout(v, prior, y, f, fit)
        curve = [float(assess((prior[cal]+w*delta[cal]).astype('f4'), f[cal], i[cal], y[cal])['ndcg'].mean()) for w in GRID]
        weight = GRID[int(np.argmax(curve))]
        frozen[name] = dict(weight=weight, calibration=curve, fit=fitinfo)
        return prior + weight * delta
    common = arm('common', x[:, :5], offset)
    real = arm('real', x[:, 5:8], common)
    sham = arm('sham', x[:, 8:11], common)
    judge = official_scorer()
    waves = {}
    for name, mask in {'early':(t > FIT_END) & (t <= TUNE_END), 'late':t > TUNE_END}.items():
        ff, ii, yy = f[mask], i[mask], y[mask]
        eligible = x[mask, 4] > 0
        upper = base[mask].copy()
        upper[eligible] = np.where(yy[eligible] != 0, upper.max()+1, upper.min()-1)
        scores = {k:assess(v[mask].astype('f4'),ff,ii,yy,judge) for k,v in
                  dict(parent=offset,common=common,real=real,sham=sham).items()}
        best = assess(upper,ff,ii,yy,judge)
        waves[name] = dict(feeds=len(scores['parent']['ndcg']), any_votes=int((x[mask,0]>0).sum()),
            mixed_candidates=int(eligible.sum()), mixed_positives=int(yy[eligible].sum()),
            mixed_feeds=len(np.unique(ff[eligible])),
            bound_over_parent=compare(best,scores['parent'],yy)['delta'],
            ndcg={k:v['summary']['ndcg'] for k,v in scores.items()},
            contrasts={k:compare(scores[a],scores[b],yy) for k,a,b in
                [('real_parent','real','parent'),('real_common','real','common'),('real_sham','real','sham'),('common_parent','common','parent')]})
    result = dict(bank=info, calibration=frozen, waves=waves, anchor16=anchor16)
    file = HERE / ('anchor16-results.json' if anchor16 else 'results.json')
    file.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:[r['mixed_candidates'],r['mixed_positives'],r['bound_over_parent'],r['contrasts']['real_parent']['delta']]
                      for k,r in waves.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--anchor16', action='store_true')
    main(parser.parse_args().anchor16)
