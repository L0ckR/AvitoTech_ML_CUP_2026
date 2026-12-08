"""Source-only graded targets from the prefix between two observed train histories."""
import hashlib
import json
import numba as nb
import numpy as np
import polars as pl
from ..dec04_ensemble.mixer import HOST
from ..dec04_signal.competition import load
from ..fdx_pilot.blend import FLAT

OUT = HOST / 'dec05_delayed'


@nb.njit
def outcomes(first, second, co, n, ho, nh, ci, hi, et, src):
    starts = np.zeros(len(first)+1, np.int64)
    starts[1:] = np.cumsum(n[first])
    seen = np.zeros(starts[-1], np.uint8)
    deep = np.zeros(starts[-1], np.uint8)
    boundary = np.full(len(first), -1, np.int32)
    for k in range(len(first)):
        i, j = first[k], second[k]
        a, b = ho[i], ho[j]
        if nh[i]<8 or nh[j]<8:
            continue
        hits = 0
        cut = -1
        for p in range(nh[j]-7):
            if hi[b+p]!=hi[a]:
                continue
            match = True
            for z in range(8):
                if hi[b+p+z]!=hi[a+z] or et[b+p+z]!=et[a+z] or src[b+p+z]!=src[a+z]:
                    match = False
                    break
            if match:
                hits += 1
                cut = p
        if hits!=1:
            continue
        boundary[k] = cut
        previous = set(hi[a:a+nh[i]])
        proposals = {ci[co[i]+z]: starts[k]+z for z in range(n[i])}
        for z in range(cut):
            item = hi[b+z]
            if item>0 and item not in previous and item in proposals:
                row = proposals[item]
                seen[row] = min(255,seen[row]+1)
                if et[b+z]!=1:
                    deep[row] = 1
    return starts, boundary, seen, deep


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    table = pl.read_parquet(FLAT/'train/feeds.parquet')
    with np.load(HOST/'dec04_native/panel-density160.npz') as dat:
        roster = dat['roster']
    u, t = [table[k].to_numpy() for k in ('user_id','timestamp')]
    banned = np.concatenate([pl.read_parquet(FLAT/s/'feeds.parquet', columns=['user_id'])['user_id'].to_numpy() for s in ('val','test')])
    kept = roster[(u[roster]>0) & ~np.isin(u[roster],banned)]
    q = kept[np.lexsort((t[kept],u[kept]))]
    a, b = q[:-1], q[1:]
    valid = (u[a]==u[b]) & (t[b]>t[a])
    a, b = a[valid], b[valid]
    order = np.argsort(a)
    a, b = a[order], b[order]
    co,n,ho,nh = [table[key].to_numpy().astype('i8') for key in ('cand_off','M','hist_off','H')]
    off,prefix,seen,deep = outcomes(a,b,co,n,ho,nh, *[load('train', k) for k in ('cand_item_id','hist_item_id','hist_event_type','hist_event_source')])
    valid = prefix>=0
    rows = np.repeat(valid,n[a])
    ids = a[valid]
    m = n[ids]
    rr = np.arange(m.sum()) + np.repeat(co[ids]-(m.cumsum()-m),m)
    clicked = load('train','cand_target')[rr]
    seen,deep=seen[rows],deep[rows]
    np.savez(OUT/'labels.npz', ids=ids, later=b[valid], seen=seen, deep=deep, click=clicked, prefix=prefix[valid], sizes=m,
             user=u[ids], ts=t[ids], gap=t[b[valid]]-t[ids])
    r=dict(panel=len(roster), repeated_pairs=len(a), aligned_pairs=len(ids), positive=int(clicked.sum()), rows=len(clicked),
        delayed_positive=int(((seen>0)&(clicked==0)).sum()), delayed_deep=int(((deep>0)&(clicked==0)).sum()),
        confirmed_clicks=int(((seen>0)&(clicked==1)).sum()), confirmed_deep_clicks=int(((deep>0)&(clicked==1)).sum()),
        roster_sha256=hashlib.sha256(roster.astype('<i8').tobytes()).hexdigest())
    (OUT/'labels.json').write_text(json.dumps(r,indent=2)+'\n')
    print(r,flush=True)


if __name__=='__main__':
    run()
