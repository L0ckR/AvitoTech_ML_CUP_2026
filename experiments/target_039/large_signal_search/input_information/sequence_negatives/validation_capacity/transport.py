"""Compare source-trained choices with the incumbent in target-centered offline quartets."""
import json
import numpy as np
import polars as pl
from .measure import HERE, native, inputs, components
from .learned import SOURCE


def main():
    f,i,y,b,_,waves=inputs()
    data,_=native.prepare_validation(native.load_state(666))
    keys=data.keys.with_row_index('raw').sort('feed_id','item_id')
    predkeys=pl.read_parquet(SOURCE/'val-keys.parquet')
    np.testing.assert_array_equal(predkeys['feed_id'],f)
    np.testing.assert_array_equal(predkeys['item_id'],i)
    np.testing.assert_array_equal(keys['item_id'],i)
    np.testing.assert_array_equal(keys['feed_id'],f)
    raw=keys['raw'].to_numpy();cats=data.category.numpy()[raw]
    preds={'incumbent':b,**{k:np.load(SOURCE/('val-'+k+'.npy')) for k in ('real','sham','item')}}
    st,n=components(f)
    out={}
    for phase in ('early','late'):
        summaries={}
        mask=waves[phase][st]
        by_rule={'similarity':[],'nearest_incumbent_score':[]}
        for a,size in zip(st[mask],n[mask]):
            sl=slice(a,a+size)
            pos=np.flatnonzero(y[sl]==1);neg=np.flatnonzero(y[sl]==0)
            if len(neg)<3:
                continue
            v=data.items.numpy()[raw[sl]].astype('f4')
            v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
            sim=v[pos]@v[neg].T
            eligible=(sim>=.85)&(cats[sl][pos,None]==cats[sl][neg])&(cats[sl][pos,None]>0)
            p=np.flatnonzero(eligible.sum(1)>=3)
            if not len(p):
                continue
            # Only one independently observable outcome per feed in this diagnosis.
            keys0=i[a+pos[p]].astype('u8')*np.uint64(11400714819323198485)
            choose=p[keys0.argmin()]
            pp=a+pos[choose]
            endpoint=neg[eligible[choose]]+a
            confidence=sim[choose,eligible[choose]]
            for rule,cost in [('similarity',-confidence),('nearest_incumbent_score',abs(b[pp]-b[endpoint]))]:
                near=endpoint[np.lexsort((i[endpoint],cost))[:3]]
                by_rule[rule].append([pp,*near])
        for rule,rows in by_rule.items():
            ix=np.asarray(rows)
            margins={k:v[ix[:,0],None].astype('f8')-v[ix[:,1:]] for k,v in preds.items()}
            base_sign=np.sign(margins['incumbent'])
            tab={}
            for k,d in margins.items():
                sign=np.sign(d);m=sign!=base_sign
                # A tie at top splits credit uniformly across top items in this
                # selection-only diagnostic; the official metric is measured elsewhere.
                scale=1+(d==0).sum(1)
                tab[k]=dict(pair=float(((sign+1)/2).mean()),top=float(((d.min(1)>=0)/scale).mean()),
                            disagrees=int(m.sum()),wins_on_disagreement=float(((sign[m]+1)/2).mean()) if m.any() else None)
            summaries[rule]=dict(feeds=len(rows),choices=tab)
        out[phase]=summaries
    (HERE/'transport.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)


if __name__=='__main__':main()
