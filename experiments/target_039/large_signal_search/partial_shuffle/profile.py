"""Discover periodic policy discontinuities on early dates and test on later train dates."""
import json
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-partial-shuffle')
SCORES = Path('/tmp/avito-position-permutation/scores')
INVENTORY = Path('/tmp/avito-expand120-20261120/raw-inventory.json')
CUT = 1789516800  # September 16 UTC
MAX_POS = 240
WIDTHS = (4,5,6,8,10,12,15,16,20,24,25,30,32,40,50)
FIELDS = ['count','signed_teacher','teacher_distance','category_distance','left_positive','right_positive']


def rollup():
    WORK.mkdir(exist_ok=True)
    score = pl.read_parquet(sorted(SCORES.glob('part-*.parquet')))
    assert score['feed_id'].n_unique() == len(score)
    raw = json.loads(INVENTORY.read_text())
    all_files = list(raw.values())
    accum = np.zeros((2, MAX_POS, len(FIELDS)), float)
    processed = 0
    for path in all_files:
        data = (pl.scan_parquet(path).select('feed_id','pos','category_id','target')
                .filter(pl.col('feed_id').is_in(score['feed_id'].implode())).collect().join(score,on='feed_id'))
        if not len(data):
            continue
        processed += len(data)
        d = data.select('feed_id','timestamp',pl.col('pos').list.len().alias('n'),'pos','category_id','target','rank2')
        # rank2 is stored in original position order. Real positions can contain gaps.
        raw_rows = d.select('feed_id','timestamp','n','pos','category_id','target').explode('pos','category_id','target').sort('feed_id','pos')
        ranks = d.sort('feed_id').select('rank2').explode('rank2')['rank2'].to_numpy()
        f,p,n,t,c,y = (raw_rows[name].to_numpy() for name in ['feed_id','pos','n','timestamp','category_id','target'])
        tr = ranks.astype(np.float32)/(2*n)
        ok = (f[:-1]==f[1:]) & (p[1:]==p[:-1]+1) & (p[1:]<MAX_POS) & (p[:-1]>=0)
        idx = p[1:][ok].astype(np.int32)+MAX_POS*(t[1:][ok]>=CUT)
        diff = tr[:-1][ok]-tr[1:][ok]
        for j, value in enumerate((None,diff,abs(diff),c[:-1][ok]!=c[1:][ok],y[:-1][ok],y[1:][ok])):
            accum[:,:,j]+=np.bincount(idx,weights=value,minlength=2*MAX_POS).reshape(2,-1)
    assert processed == len(score)
    return accum, processed


def patterns(a):
    # Local contrasts remove the smooth decline in position score, exposure and depth-selection effects.
    v = a[:,1:]/np.maximum(a[:,0:1],1)
    n = a[:,0]
    res=[]
    for width in WIDTHS:
        for phase in range(width):
            ix = np.arange(12,MAX_POS-3)
            ix=ix[(ix%width==phase)&(n[ix-2]>100)&(n[ix+2]>100)]
            w = n[ix]
            offset=(-2,-1,1,2)
            base = sum(v[ix+s] for s in offset)/len(offset)
            delta = v[ix]-base
            m = np.average(delta,weights=w,axis=0)
            # need repeated boundaries of the same sign within the observed depth range
            res.append(dict(width=width,phase=phase,boundaries=len(ix),edges=int(w.sum()),
                            delta=dict(zip(FIELDS[1:],map(float,m))),
                            fraction_positive_signed=float(np.mean(delta[:,0]>0))))
    return res


def main():
    accum, n = rollup()
    np.save(WORK/'raw.npy',accum)
    early,late = map(patterns,accum)
    best = max(range(len(early)), key=lambda i: early[i]['delta']['signed_teacher'] if early[i]['boundaries']>=5 else -10)
    peaks = sorted(range(len(early)),key=lambda i:-early[i]['delta']['signed_teacher'])[:10]
    out={'feeds':n,'before_cut':CUT,'discovery':early[best],'replication':late[best],
         'top_periods':[[early[i],late[i]] for i in peaks],
         'adjacent_edges':[int(x[:,0].sum()) for x in accum]}
    for s,a in zip(['early','late'],accum):
        allpos=np.arange(1,MAX_POS)
        mean=a[allpos,1]/a[allpos,0]
        out[s+'_profile_top']=[(int(allpos[j]),float(mean[j])) for j in np.argsort(-mean)[:18]]
    (HERE/'profile.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k !='top_periods'}))


if __name__ == '__main__':
    main()
