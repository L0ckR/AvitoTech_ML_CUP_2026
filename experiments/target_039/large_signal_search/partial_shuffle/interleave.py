"""Detect alternating candidate sources even when each feed starts on an arbitrary phase."""
import json
import numpy as np
import polars as pl

from .profile import CUT,HERE,INVENTORY,SCORES


def run():
    scores=pl.read_parquet(sorted(SCORES.glob('part-*.parquet')))
    raw=json.loads(INVENTORY.read_text())
    total=np.zeros((2,15,4))
    diffs=np.zeros((2,15,2))
    for path in raw.values():
        feed=(pl.scan_parquet(path).filter(pl.col('feed_id').is_in(scores['feed_id'].implode()))
              .select('feed_id','pos','category_id').collect().join(scores,on='feed_id').sort('feed_id'))
        if not len(feed): continue
        d=feed.select('feed_id','pos','category_id').explode('pos','category_id').sort('feed_id','pos')
        f,p,c=(d[c].to_numpy() for c in ['feed_id','pos','category_id'])
        n=feed['pos'].list.len().to_numpy().astype(np.int32)
        t=np.repeat((feed['timestamp'].to_numpy()>=CUT).astype(np.int32),n)
        x=feed.select('rank2').explode('rank2')['rank2'].to_numpy().astype(np.float32)/(2*np.repeat(n,n))-.5
        # Each anchor contributes to every lag. Require all positions in its frame to be present.
        eligible=(f[14:]==f[:-14]) & (p[14:]==p[:-14]+14)
        idx=np.flatnonzero(eligible)
        for lag in range(1,15):
            j=idx+lag
            categories=c[idx]==c[j]
            dist=abs(x[idx]-x[j])
            for dest,w in enumerate((None,categories,dist,x[idx]*x[j])):
                total[:,lag,dest]+=np.bincount(t[idx],weights=w,minlength=2)
    measures=total[:,1:,1:]/total[:,1:,:1]
    excess=measures[:,1:-1,:]-.5*(measures[:,:-2,:]+measures[:,2:,:])
    choose=int(np.argmax(excess[0,:,0]))
    rows=[]
    for wave,phase in enumerate(['early','late']):
        rows.append({'wave':phase,'positions':int(total[wave,1,0]),'chosen_lag':choose+2,
                     'excess_same_category':excess[wave,choose,0], 'excess_teacher_distance':excess[wave,choose,1],
                     'excess_teacher_product':excess[wave,choose,2],
                     'lag_profile':{str(j+1):[float(v) for v in measures[wave,j,:]] for j in range(14)}})
    (HERE/'interleave.json').write_text(json.dumps(rows,indent=2)+'\n')
    print([{k:v for k,v in d.items() if k!='lag_profile'} for d in rows])


if __name__=='__main__':
    run()
