"""Replay third-only comparisons from raw menus; explicitly enumerate each leave-two-out test."""
import json

import numpy as np
import polars as pl
from ...sequential_transducer.stage import inventory
from .data import ar,HERE,WORK,TRAJ,ROOT


def surface(focal,cats,x,fc,sd):
    delta=(x-focal)/sd;pos=(delta>1e-6).sum(1);neg=(delta< -1e-6).sum(1)
    close=1/(1+(delta*delta).mean(1))
    z=np.column_stack([close,close**2,close[:,None]*delta/(1+abs(delta)),
                      close*((pos>0)&(neg==0)),close*((neg>0)&(pos==0)),close*(pos>=4),close*(neg>=4)])
    return np.column_stack([z,z*(cats==fc)[:,None]])


def raw_rows(split,feed):
    files=inventory(split);wanted=set(feed);out={}
    fields=['feed_id','item_id','category_id',*[f'f{i}' for i in range(1,6)]]
    for num,path in sorted(files.items()):
        local=ar(ROOT/split/f'{num:03d}','feed')
        needed=wanted&set(local.tolist())
        if not needed:continue
        for r in pl.read_parquet(path,columns=fields).filter(pl.col('feed_id').is_in(list(needed))).iter_rows(named=True):
            out[r['feed_id']]=(np.array(r['item_id']),np.array(r['category_id']),np.column_stack([r[k] for k in fields[3:]]))
    assert set(out)==wanted
    return out


def main():
    sd=np.array(json.loads((HERE/'bank.json').read_text())['scale'])
    root=TRAJ/'early-same'
    roster=ar(root,'roster')
    select=np.linspace(0,len(roster)-1,20,dtype=int)
    raw=raw_rows('train',roster[select,2:4].ravel())
    src=np.load(WORK/'early-same.npz')['real'].reshape(-1,2,2,22)
    errors=[]
    for n in select:
        a,b,first,second=roster[n,:4]
        for h,(i,j,f) in enumerate([(a,b,first),(b,a,second)]):
            ids,c,x=raw[f];rest=(ids!=i)&(ids!=j)
            assert rest.sum()==len(ids)-2
            for m,item in enumerate((i,j)):
                arow=np.flatnonzero(ids==item)[0]
                ref=surface(x[arow],c[rest],x[rest],c[arow],sd).mean(0)
                errors.append(np.max(abs(ref-src[n,h,m])))
    f=ar(WORK,'val-f');item=ar(WORK,'val-i');feat=ar(WORK,'val-real')
    feeds,starts,size=np.unique(f,return_index=True,return_counts=True)
    choose=np.array([np.flatnonzero(size==s)[0] for s in (5,6,8,10,12,16,20)])
    val=raw_rows('val',feeds[choose]);verr=[]
    for g in choose:
        ids,c,x=val[feeds[g]];o=np.argsort(ids);ids,c,x=ids[o],c[o],x[o];n=len(ids);s=starts[g]
        np.testing.assert_array_equal(item[s:s+n],ids)
        pair=np.zeros((n,n,22))
        for i in range(n):
            z=surface(x[i],c,x,c[i],sd)
            for j in range(n):
                if i==j:continue
                rest=np.arange(n);rest=rest[(rest!=i)&(rest!=j)]
                pair[i,j]=z[rest].mean(0)
        expected=(pair-pair.transpose(1,0,2)).sum(1)/(n-1)
        verr.append(np.max(abs(expected-feat[s:s+n])))
    assert max(errors)<5e-6 and max(verr)<5e-6,(max(errors),max(verr))
    out=dict(source_distinct_raw_menus=len(raw),source_focal_reconstruction_errors=max(errors),
             official_raw_menus=len(verr),official_exhaustive_average_of_pairwise_contrasts_max_abs_error=max(verr))
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
