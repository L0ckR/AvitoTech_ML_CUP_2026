"""Attainable NDCG with outcome-perfect ordering inside frozen catalog clusters."""
import json
import numpy as np
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,components,assess,compare,official_scorer
from .stage import WORK,HERE,NAMES

def score_inside(group,rank,utility,i):
    # A group's old rank slots stay fixed, with ties in utility broken by the old rank.
    old=np.lexsort((rank,group))
    now=np.lexsort((i,rank,-utility,group))
    out=np.empty(len(rank),'f4');out[now]=-rank[old]
    return out

def main():
    pack=np.load(WORK/'groups.npz',allow_pickle=False);d,b,old,meta=make_baseline()
    f,i,y,t,cal=[d[k] for k in ('f','i','y','t','prior')]
    assert np.array_equal(pack['f'],f) and np.array_equal(pack['i'],i)
    starts,size=components(f);judge=official_scorer();gs=pack['groups'];edge=pack['edges']
    regions={'fit':old,'calibration':cal,'early':(t>FIT_END)&(t<=TUNE_END),'late':t>TUNE_END}
    res={}
    for w,m in regions.items():
        ff,ii,yy,bb=f[m],i[m],y[m],b[m]
        base=assess(bb,ff,ii,yy,judge)
        r=base['rank'];a,n=components(ff)
        disc=1./np.log2(1.+r);idcg=np.r_[0,(1./np.log2(np.arange(n.max())+2.)).cumsum()][np.add.reduceat(yy,a).astype('i4')]
        assert idcg.min()>0
        out={}
        for j,spec in enumerate(NAMES):
            g=gs[m,j];cells,count=np.unique(g,return_counts=True)
            k=np.bincount(g,weights=yy,minlength=len(f));support=np.bincount(g,minlength=len(f))[g]>1
            mixed=k[cells]*(count-k[cells])>0
            predicted=score_inside(g,r,yy.astype('i4'),ii)
            st=assess(predicted,ff,ii,yy,judge)
            dem=compare(st,base,yy);cs0=dem['delta']
            assert np.all(st['ndcg']>=base['ndcg']-1.e-12)
            # Verify explicitly via the top K discounts of each cell, independently of the scoring transform.
            order=np.lexsort((-disc,g));newgroup=g[order];stpos=np.r_[0,np.flatnonzero(np.diff(newgroup))+1]
            slot=np.arange(len(g))-np.maximum.accumulate(np.where(np.r_[True,newgroup[1:]!=newgroup[:-1]],np.arange(len(g)),0))
            gain=np.zeros(len(g));gain[order]=(slot<k[newgroup])*disc[order]
            expected=float((np.add.reduceat(gain,a)/idcg-base['ndcg']).mean())
            np.testing.assert_allclose(expected,cs0,atol=1e-12,rtol=0)
            out[spec]=dict(oracle_delta=cs0,ndcg=float(st['ndcg'].mean()),swappable_rows=int(support.sum()),
                            swappable_positives=int(yy[support].sum()),mixed_groups=int(mixed.sum()),
                            groups_with_alternatives=int((count>1).sum()),largest_component=int(count.max()),
                            swappable_feeds=int(np.maximum.reduceat(support,a).sum()),edges=int(edge[m[starts],j].sum()),
                            helped_feeds=dem['feeds_helped'],top1_possible_fixes=dem['top1_helped'],deep_to_top10=dem['deep_to_top10'])
        res[w]=dict(feeds=len(a),rows=len(ff),positives=int(yy.sum()),base=float(base['ndcg'].mean()),specifications=out)
        print(w,{k:round(v['oracle_delta'],6) for k,v in out.items()},flush=True)
    (HERE/'oracle.json').write_text(json.dumps(dict(base_sha=meta['prior_sha256'],waves=res),indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
