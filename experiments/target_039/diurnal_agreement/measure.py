"""Test cross-user and item diurnal signatures from earlier production snapshots."""

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from experiments.target_039.new_signal.positive_regimes import (
    FIT_END,
    KEYS,
    R02,
    TUNE_END,
    design,
    load_frame,
    ordinal,
    per_feed_ndcg,
    score_frame,
)
from experiments.target_039.retrieval.measure import (
    TRAIN,
    VAL,
    item_vectors,
    load_vectors,
    paired_statistics,
)
from experiments.target_039.strong_supervision.measure import objective

CUT = 1789430400   # 15 September 2026 UTC
SEED = 381913
USER = 'user_embedding'
HIST = ['history__item_id', 'history__category_id', 'history__item_id__embedding_idx']
CAND = ['item_id', 'category_id', 'item_id__embedding_idx']
CATEGORIES = 64
R_FIELD = ['feed_id', 'user_id', 'timestamp', USER, 'target', *CAND, HIST[1]]


def time_basis(timestamp):
    angle = (timestamp % 86400) * (2 * np.pi / 86400)
    return np.column_stack((np.cos(angle), np.sin(angle), np.cos(2 * angle), np.sin(2 * angle)))


def unit(v):
    x = np.asarray(v, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def donors(paths, r):
    users = r['user_id'].filter(r['user_id'] > 0).unique().implode()
    meta = (pl.scan_parquet(paths).select('feed_id', 'timestamp', 'user_id')
            .filter((pl.col('user_id') > 0) & ~pl.col('user_id').is_in(users))
            .sort('timestamp', 'feed_id').unique('user_id', keep='first').collect())
    if meta['timestamp'].max() >= r['timestamp'].min():
        raise ValueError('A production source crosses the first randomized timestamp')
    sample = pl.col('user_id').hash(SEED) % 4
    kept = meta.filter(((pl.col('timestamp') < CUT) & (sample < 2))
                       | ((pl.col('timestamp') >= CUT) & (sample == 0)))
    keys = kept['feed_id'].implode()
    histories = (pl.scan_parquet(paths).select('feed_id', USER, *[pl.col(x).list.head(12) for x in HIST])
                 .filter(pl.col('feed_id').is_in(keys)).collect()
                 .join(kept, on='feed_id', validate='1:1').sort('feed_id'))
    if len(histories) != len(kept):
        raise ValueError('Missing source history')
    return histories


def flatten_recent(frame):
    fields = ['timecode', *HIST]
    data = (frame.select('feed_id', (pl.col('timestamp') % 86400).alias('timecode'), *HIST)
            .explode(*HIST).filter((pl.col(HIST[0]) > 0) & (pl.col(HIST[2]) >= 0))
            .unique(['feed_id', HIST[0]], keep='first').sort('feed_id', HIST[0]))
    return data.select(fields)


def by_category_mean(x, cat):
    return np.column_stack([np.bincount(cat, weights=col, minlength=CATEGORIES) for col in x.T]) / \
        np.bincount(cat, minlength=CATEGORIES)[:, None].clip(1)


def ridge(x, y):
    x, y = (np.ascontiguousarray(arr, dtype=np.float32) for arr in (x,y))
    cov = x.T @ x
    cov.flat[::cov.shape[0] + 1] += 0.001 * len(x)
    return np.linalg.solve(cov, x.T @ y)


def witness(y, offset, predicted):
    old = np.square(y - offset).mean()
    new = np.square(y - offset - predicted).mean()
    return {'baseline_mse':float(old), 'model_mse':float(new), 'relative_mse_reduction':float(1 - new/old),
            'first_phase_rms':float(np.sqrt(np.square(predicted[:, :2]).mean())),
            'second_phase_rms':float(np.sqrt(np.square(predicted[:, 2:]).mean()))}


def fit_phase(paths, r):
    df = donors(paths, r)
    before = df.filter(pl.col('timestamp') < CUT)
    after = df.filter(pl.col('timestamp') >= CUT)
    ux = unit(before[USER].cast(pl.Array(pl.Int8,128)).to_numpy())
    uy = time_basis(before['timestamp'].to_numpy())
    good = ux.any(1)
    um, up = ux[good].mean(0), uy[good].mean(0)
    wu = ridge(ux[good] - um, uy[good] - up)
    witness_x = unit(after[USER].cast(pl.Array(pl.Int8,128)).to_numpy())
    witness_y = time_basis(after['timestamp'].to_numpy())
    keep = witness_x.any(1)
    u_witness = witness(witness_y[keep], up, (witness_x[keep] - um) @ wu)
    v = load_vectors(TRAIN)
    fit_item = flatten_recent(before)
    held_item = flatten_recent(after)
    x = item_vectors(fit_item[HIST[2]], fit_item[HIST[0]], v)
    known = x.any(1)
    x = x[known]
    cats = fit_item[HIST[1]].to_numpy()[known]
    y = time_basis(fit_item['timecode'].to_numpy()[known])
    cm, cp = by_category_mean(x, cats), by_category_mean(y, cats)
    wi = ridge(x - cm[cats], y - cp[cats])
    cx = item_vectors(held_item[HIST[2]], held_item[HIST[0]], v)
    k = cx.any(1)
    cat = held_item[HIST[1]].to_numpy()[k]
    yy = time_basis(held_item['timecode'].to_numpy()[k])
    i_witness = witness(yy, cp[cat], (cx[k] - cm[cat]) @ wi)
    print(json.dumps({'user': u_witness,'recent_item': i_witness}),flush=True)
    return (um, wu, cm, wi), {
        'production_shards':len(paths),'fit_users':before.height,'held_users':after.height,
        'fit_recent_item_events':int(known.sum()),'held_recent_item_events':int(k.sum()),
        'held_user_phase':u_witness, 'held_recent_item_phase':i_witness,
    }


def shuffle_users(r, valid):
    # Keep observed UTC time, temporal fold, recorded history length, and dominant category.
    ts = r['timestamp'].to_numpy()
    l = r[HIST[1]].list.len().to_numpy()
    lengths = np.digitize(l,[32,96,192])
    categories = r[HIST[1]].to_list()
    main = np.asarray([np.bincount(cat[:32], minlength=CATEGORIES).argmax() if cat else -1 for cat in categories])
    freq = np.bincount(main[main>=0],minlength=CATEGORIES)
    primary = np.argsort(-freq,kind='stable')[:10]
    dominant = np.full(len(main),10,dtype=np.int32)
    for i, v in enumerate(primary):
        dominant[main==v]=i
    waves=(ts>FIT_END).astype(np.int32)+(ts>TUNE_END)
    key = (((waves * 6 + (ts % 86400 // 14400)) * 4 + lengths) * 11 + dominant)
    users = r['user_id'].to_numpy()
    users = np.where(users>0,users,-np.arange(len(users))-1)
    rng=np.random.default_rng(SEED)
    take=np.arange(len(r))
    for value in np.unique(key):
        ids=np.flatnonzero((key==value)&valid)
        if len(ids)<2:
            continue
        ids=ids[np.lexsort((rng.random(len(ids)),users[ids]))]
        largest=np.diff(np.r_[0,np.flatnonzero(np.diff(users[ids]))+1,len(ids)]).max()
        if largest*2<=len(ids):
            take[ids]=np.roll(ids,largest)
    return take


def r_features(raw, model):
    um, wu, cm, wi = model
    ux = unit(raw[USER].cast(pl.Array(pl.Int8,128)).to_numpy())
    available = ux.any(1)
    user = (ux - um) @ wu
    donor = shuffle_users(raw, available)
    movable = donor != np.arange(len(raw))
    basis = time_basis(raw['timestamp'].to_numpy())
    u_time = np.stack([np.einsum('ij,ij->i',user[:,s],basis[:,s])
                       for s in (slice(0,2),slice(2,4))],axis=1)
    flat = raw.select('feed_id',*CAND,'target').explode(*CAND,'target')
    group = np.repeat(np.arange(len(raw)), raw['item_id'].list.len().to_numpy())
    ids, cats, idx = (flat[k].to_numpy() for k in CAND)
    features = np.zeros((len(flat), 16),np.float32)
    valid = np.zeros(len(flat),bool)
    v = load_vectors(VAL)
    for start in range(0, len(flat),32768):
        part = slice(start,start+32768)
        g = group[part]
        x = item_vectors(idx[part],ids[part],v)
        item = (x - cm[cats[part]]) @ wi
        item[~x.any(1)] = 0
        eligible = movable[g] & x.any(1)
        valid[part] = eligible
        i_time = [np.einsum('ij,ij->i',item[:,s],basis[g,s]) for s in (slice(0,2),slice(2,4))]
        features[part,:12]=np.column_stack((item,user[g],u_time[g],*i_time))
        for index, g_user in enumerate((g,donor[g])):
            for code, s in enumerate((slice(0,2),slice(2,4))):
                features[part,12+2*index+code]=np.einsum('ij,ij->i',item[:,s],user[g_user,s])*eligible
    return flat.select(*KEYS,'target').with_columns(*[pl.Series(f'f{i}',features[:,i]) for i in range(16)],
                                                      pl.Series('supported',valid)).sort(KEYS)


def rank(frame, d, f):
    times = d['times']
    known = d['users']
    early = times <= FIT_END
    fit_feed = early & ~np.isin(known, known[~early & (known > 0)])
    fit, hold = fit_feed[d['row_group']], (~early)[d['row_group']]
    counts = d['groups'][fit_feed]
    starts = np.r_[0, counts.cumsum()[:-1]]
    y = d['candidate_labels']
    target = y[fit] / np.repeat(np.add.reduceat(y[fit], starts), counts)
    anchor = d['anchor']
    params = {'objective': objective(anchor[fit],target,starts,counts), 'num_leaves':15,
              'min_data_in_leaf':256, 'learning_rate':.035, 'lambda_l2':6, 'max_bin':63,
              'num_threads':3,'seed':SEED,'deterministic':True,'force_col_wise':True,
              'metric':'None','verbosity':-1}
    x = np.column_stack((d['matrix'], f.select([f'f{i}' for i in range(12)]).to_numpy(),f['supported']))
    ref = score_frame(R02/'ensemble-validation.parquet',frame.filter(hold)).to_numpy()
    np.testing.assert_array_equal(ref,d['exact_r02'][hold])
    a, b = (key[hold] for key in d['keys'])
    results = {'r02':per_feed_ndcg(a,y[hold],ref)[1]}
    for tag, cols in (('phase_main', []), ('agreement', ['f12','f13']), ('placebo', ['f14','f15'])):
        extra = f.select(cols).to_numpy() if cols else np.zeros((len(f),0))
        data = np.column_stack((x,extra)).astype(np.float32)
        model = lgb.train(params,lgb.Dataset(data[fit],np.zeros(fit.sum(),np.float32)),num_boost_round=48)
        sort = ordinal(a,b,anchor[hold]+model.predict(data[hold],num_threads=3))
        results[tag] = per_feed_ndcg(a,y[hold],sort)[1]
        print('fitted',tag,flush=True)
    out = {'fit_feeds':int(fit_feed.sum()),'slices':{}}
    short = d['groups'][~early]<=50
    tuning = times[~early]<=TUNE_END
    for wave, mask in (('early',tuning),('late',~tuning)):
        active = np.repeat(mask,d['groups'][~early])
        support = f['supported'].to_numpy()[hold][active]
        out['slices'][wave] = {
            'feeds':int(mask.sum()), 'rows':int(active.sum()),
            'coverage':float(support.mean()),'positive_coverage':float(support[y[hold][active]>0].mean()),
            'ndcg':{tag:float(value[mask].mean()) for tag,value in results.items()},
            'paired':{tag:{**paired_statistics((results['agreement']-value)[mask],known[~early][mask]),
                           'short_delta':float((results['agreement']-value)[mask&short].mean()),
                           'best_tested_order_oracle':float(np.maximum(0,results['agreement']-value)[mask].mean())}
                      for tag,value in results.items() if tag != 'agreement'},
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    paths = [entry['path'] for entry in json.loads(args.manifest.read_text()).values()]
    if len(paths)!=62 or len(set(paths))!=62:
        raise ValueError('Expected the 62 verified production shards')
    r = (pl.scan_parquet(sorted((VAL/'impressions').glob('*.parquet')))
         .select(R_FIELD).sort('feed_id').collect())
    phases, witness = fit_phase(paths,r)
    frame, nn = load_frame()
    f = r_features(r,phases)
    if not f.select(*KEYS,'target').equals(frame.select(*KEYS,'target')):
        raise ValueError('Unexpected randomized rows or labels')
    out = {'production':witness,'ranking':rank(frame,design(frame,nn),f)}
    args.output.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
