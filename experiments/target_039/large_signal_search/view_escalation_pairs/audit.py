"""Replay the source target and context for a deterministic sample of independent raw histories."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,FILES,HC
def main():
    with np.load(WORK/'pairs.npz') as f:z={k:f[k] for k in f.files}
    order=np.argsort(z['fid']);keys=z['fid'][order];rng=np.random.default_rng(977)
    rows=0;ev=0;examined=0
    for path in FILES[9::35]:
        d=pl.read_parquet(path,columns=['feed_id','user_id',*HC]);q=d['feed_id'].to_numpy()
        pi=np.searchsorted(keys,q).clip(max=len(keys)-1);ok=np.flatnonzero(keys[pi]==q)
        for rr in rng.choice(ok,min(12,len(ok)),replace=False):
            j=order[pi[rr]];feed,uid,*vals=d.row(int(rr))
            ids,ve,ca,tp,src=[np.asarray(a) for a in vals]
            a,b,e=[int(z[k][j]) for k in ['pi','ni','event_index']]
            assert feed==z['fid'][j] and uid==z['uid'][j]
            assert tp[a]==tp[b]==1 and src[a]==src[b] and ca[a]==ca[b]
            assert min(a,b)>=24 and 1<=min(a,b)-e<=24 and 0<abs(a-b)<=8
            assert ids[e]==ids[a] and 2<=tp[e]<=9 and src[e]==1
            for k in [a,b]:
                assert np.flatnonzero((tp==1)&(ids==ids[k])).max()==k
            ha=np.flatnonzero((ids==ids[a])&(tp>=2)&(tp<=9)&(src==1)&(np.arange(len(tp))<a))
            hb=np.flatnonzero((ids==ids[b])&(tp>=2)&(tp<=9)&(src==1)&(np.arange(len(tp))<b))
            assert ha.max()==e and len(hb)==0
            hist=[];seen=set([ids[a],ids[b]]);vec=set([ve[a],ve[b]])
            for t in range(max(a,b)+1,len(ids)):
                if ids[t]<=0 or ve[t]<0 or ids[t] in seen or ve[t] in vec:continue
                hist.append(t);seen.add(ids[t]);vec.add(ve[t])
                if len(hist)==16:break
            for key,x in [('hx',ve),('hc',ca),('ht',tp),('hs',src)]:
                assert np.array_equal(z[key][j,:len(hist)],x[hist]) and np.all(z[key][j,len(hist):]==-1)
            rows+=1;ev+=len(hist);examined+=len(tp)
    out=dict(rows=rows,raw_events=examined,raw_context_events=ev,target_source_checks='passed',strict_temporal_checks='passed',exact_id_and_index_exclusion='passed')
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
