"""Real and negative-control exposure comparisons for an exact listing across four buyers."""
from pathlib import Path
import json
import numpy as np
import polars as pl


HERE = Path(__file__).resolve().parent
PANEL = Path('/tmp/avito-within-item-competition-v2')
CUT = 1789430400
DAY = 86400


def prior(d):
    """Most recent eligible earlier buyer of the exact ID, independent of target or slot."""
    ids, user, t, cat = (d[k] for k in ('item_id', 'user_id', 'timestamp', 'category'))
    band = np.digitize(d['size'], [120])
    order = np.lexsort((d['feed_id'], t, band, cat, ids))
    out = np.full(len(t), -1, 'i4')
    # Common two-day embargo keeps both donor slots prior even if the focal pair spans two days.
    group = np.cumsum(np.r_[False, (ids[order[1:]] != ids[order[:-1]]) |
                                    (cat[order[1:]] != cat[order[:-1]]) |
                                    (band[order[1:]] != band[order[:-1]])])
    times = t[order].astype('i8') - int(t.min()) + 7 * DAY
    key = group * (times.max() + DAY) + times
    last = np.searchsorted(key, key - 2 * DAY, side='left') - 1
    for lag in range(16):
        valid = (last >= lag) & (out[order] < 0)
        i, j = order[valid], order[last[valid] - lag]
        keep = ((out[i] < 0) & (ids[i] == ids[j]) & (cat[i] == cat[j])
                & (band[i] == band[j]) & (user[i] != user[j])
                & (t[i] - t[j] > 2 * DAY) & (t[i] - t[j] <= 5 * DAY))
        out[i[keep]] = j[keep]
    return out


def match(d, donor, period, placebo, unrestricted=False):
    item, user, t, cat, pos, size = (d[k] for k in ('item_id','user_id','timestamp','category','pos','size'))
    v = np.flatnonzero(period if unrestricted else (donor >= 0) & period)
    prior_slot = pos[donor[v]]
    x, fixed = (prior_slot, pos[v]) if placebo else (pos[v], prior_slot)
    if unrestricted:
        fixed = np.zeros_like(x)
    keep = ((x < 10) | ((x >= 15) & (x < 40))) & (fixed < 40)
    a = v[keep]
    x, fixed = x[keep], fixed[keep]
    declared = np.full(len(t), -1, 'i2')
    declared[a] = x
    sizeband = (size[a] >= 120).astype('i8')
    key = ((item[a].astype('i8') * 256 + cat[a].astype('i8') + 128) * 2 + sizeband) * 40 + fixed
    k = np.lexsort((d['feed_id'][a], t[a], key))
    a, key = a[k], key[k]
    best = np.full(len(a), np.inf, 'f4')
    other = np.full(len(a), -1, 'i4')
    for lag in range(1, 65):
        ix = np.flatnonzero(key[lag:] == key[:-lag]) + lag
        l, r = a[ix], a[ix-lag]
        dl, dr = donor[l], donor[r]
        # The two earlier assignments are both completed before the first focal slate.
        dt = t[l] - t[r]
        cond = (((declared[l] < 10) != (declared[r] < 10)) & (dt > 0) & (dt <= 2 * DAY)
                & (user[l] != user[r]))
        if not unrestricted:
            cond &= ((np.maximum(t[dl], t[dr]) < t[r]) & (user[dl] != user[dr]) &
                     (user[dl] != user[r]) & (user[dr] != user[l]))
        ix, l, r = ix[cond], l[cond], r[cond]
        if not len(ix):
            continue
        age = (t[l] - t[r]) / DAY
        dn = np.abs(np.log(size[l] / size[r]))
        f1, f2, f3 = [np.abs(d[k][l] - d[k][r]) for k in ('f1','f2','f3')]
        dm = np.abs(d['mean_similarity'][l] - d['mean_similarity'][r])
        valid = (dn < .5) & (f1 < .30) & (f2 < .25) & (f3 < .30) & (dm < .25)
        dist = age/2 + dn/.5 + f1/.30 + f2/.25 + f3/.30 + dm/.25
        if unrestricted:
            # Use the stronger two-buyer sample to match the published personal cosine as well.
            dc = np.abs(d['buyer_cos'][l] - d['buyer_cos'][r])
            valid &= dc < .04
            dist += dc/.04
        improve = valid & (dist < best[ix])
        best[ix[improve]] = dist[improve]
        other[ix[improve]] = r[improve]
    have = np.flatnonzero(other >= 0)
    rank = have[np.lexsort((a[have], best[have], item[a[have]]))]
    rank = rank[np.r_[True, item[a[rank[1:]]] != item[a[rank[:-1]]]]] if len(rank) else rank
    l, r = a[rank], other[rank]
    top = np.where(declared[l] < 10, l, r)
    deep = np.where(declared[l] < 10, r, l)
    assert len(top) == len(np.unique(item[top])) and (item[top] == item[deep]).all()
    eq = pos if placebo else pos[donor]
    assert unrestricted or (eq[top] == eq[deep]).all()
    return top, deep


def stats(d, donor, l, r):
    if not len(l):
        return {'pairs': 0}
    y, p, t = (d[k] for k in ('target', 'pos', 'timestamp'))
    history = d['recent_cos']
    h = (history[l] > -.999) & (history[r] > -.999)
    dh = history[l[h]] - history[r[h]]
    dc = d['buyer_cos'][l] - d['buyer_cos'][r]
    return {
        'pairs': len(l), 'positive_top': int(y[l].sum()), 'positive_deep': int(y[r].sum()),
        'top_only': int(((y[l] == 1) & (y[r] == 0)).sum()),
        'deep_only': int(((y[l] == 0) & (y[r] == 1)).sum()),
        'outcome_difference': float(np.mean(y[l] - y[r])),
        'history_available': int(h.sum()), 'mean_preexisting_history_cos_difference': float(dh.mean()),
        'history_favors_top': int((dh>0).sum()), 'history_favors_deep': int((dh<0).sum()),
        'mean_preexisting_buyer_cos_difference': float(dc.mean()),
        'median_gap_hours': float(np.median(abs(t[l]-t[r])) / 3600),
        'mean_slots_current_then_previous': [float(p[x].mean()) for x in (l,r)] +
                        [float(p[x].mean()) if (x >= 0).all() else None for x in (donor[l],donor[r])],
    }


def main():
    names = ['feed_id','item_id','user_id','timestamp','category','size','pos','target','f1','f2','f3',
             'mean_similarity','buyer_cos','recent_cos']
    paths = sorted((PANEL/'source').glob('*.parquet'))
    assert len(paths) == 512
    frame = pl.scan_parquet(paths).select(names).filter(pl.col('size') >= 50).collect()
    cont = pl.scan_parquet(PANEL/'continuation.parquet').select('feed_id','last_pos','other_pos','last_cat').collect()
    frame = frame.join(cont, on='feed_id', how='left', validate='m:1')
    assert frame['last_pos'].null_count() == 0
    d = {key: frame[key].to_numpy() for key in frame.columns}
    donor = prior(d)
    later = d['timestamp'] >= CUT
    repeat = np.isin(d['user_id'], np.unique(d['user_id'][later]))
    stages = {'early': ~later & ~repeat, 'late': later}
    anchor = np.where(d['last_cat']==d['category'],d['other_pos'],d['last_pos']) >= 40
    result = dict(source_shards=len(paths), stage_rows=len(frame), stage_uids=frame['user_id'].n_unique(),
                  stage_ids=frame['item_id'].n_unique(), max_time=int(d['timestamp'].max()),
                  earliest_official=int(pl.scan_parquet('/tmp/avito-model-plan/real_val/impressions/*.parquet').select(pl.col('timestamp').min()).collect().item()),
                  eligible_previous=int((donor>=0).sum()), cut=CUT, comparisons={})
    assert result['max_time'] < result['earliest_official']
    for s, mask in stages.items():
        for flag, label in [(False,'actual'),(True,'previous_other'),(False,'actual_no_prior_matching')]:
            l,r = match(d, donor, mask, flag, label == 'actual_no_prior_matching')
            both = anchor[l] & anchor[r]
            result['comparisons'][s+'_'+label] = dict(all=stats(d,donor,l,r),later_other_category=stats(d,donor,l[both],r[both]))
    (HERE/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result, ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
