"""Choose feasible disjoint competitor pairs without knowing labels; then score their attainable value."""
import json
from pathlib import Path
import numpy as np

from .measure import HERE, native, inputs, components
from ....production_budget_audit.evaluation.score import assess

CACHE=Path('/tmp/avito-sequence-negatives/fixed-matches.npz')


def matching(v,c,ids,ranks,mode):
    sim=v@v.T
    near=(sim>=.85)&(c[:,None]==c)&(c[:,None]>0)
    np.fill_diagonal(near,False)
    pool=near.sum(1)>=3
    used=~pool.copy()
    pairs=[]
    for j in np.argsort(ranks,kind='stable'):
        if used[j]:
            continue
        candidates=np.flatnonzero(near[j]&~used&(ranks>ranks[j]))
        if len(candidates)==0:
            continue
        if mode=='cosine':
            order=np.lexsort((ids[candidates],ranks[candidates],-sim[j,candidates]))
        else:
            order=np.argsort(-ranks[candidates])
        k=candidates[order[0]]
        used[[j,k]]=True
        pairs.append((j,k))
    return np.asarray(pairs,dtype='i8').reshape(-1,2)


def summarize(f,y,r,z,pair):
    a,b=pair.T
    s,n=components(f)
    idcg=np.r_[0.,(1/np.log2(2+np.arange(n.max()))).cumsum()][np.add.reduceat(y,s).astype('i4')]
    d=np.repeat(np.maximum(idcg,1),n)
    gain=(y[b].astype('f8')-y[a])*(1/np.log2(1+r[a])-1/np.log2(1+r[b]))/d[a]
    assert np.unique(pair).size==pair.size
    assert np.all(r[a]<r[b]) and np.all(f[a]==f[b])
    wanted=z[b]>z[a]
    return dict(feeds=len(s),fixed_pairs=len(pair),discordant_labels=int((y[a]!=y[b]).sum()),
                pairs_incumbent_correct=int((y[a]>y[b]).sum()),pairs_incumbent_wrong=int((y[a]<y[b]).sum()),
                oracle_delta=float(np.sum(gain.clip(min=0))/len(s)),oracle_fixed_top1=int(np.sum((r[a]==1)&(y[a]<y[b]))),
                cosine_delta=float(gain[wanted].sum()/len(s)),cosine_swaps=int(wanted.sum()),
                cosine_first_fixed=int(((r[a]==1)&(gain>0)&wanted).sum()),cosine_first_lost=int(((r[a]==1)&(gain<0)&wanted).sum()))


def main():
    f,i,y,b,_,waves=inputs()
    data,_=native.prepare_validation(native.load_state(666))
    keys=data.keys.with_row_index('raw').sort('feed_id','item_id')
    np.testing.assert_array_equal(keys['feed_id'],f)
    np.testing.assert_array_equal(keys['item_id'],i)
    ix=keys['raw'].to_numpy();cat=data.category.numpy()[ix]
    known={int(fid):j for j,fid in enumerate(data.feeds['feed_id'])}
    st,n=components(f)
    # Resolve any incumbent ties independently of the target when constructing pairs.
    order=np.lexsort((i,-b,f));r=np.empty(len(f),'i4')
    r[order]=np.arange(len(f))-np.repeat(st,n)+1
    cosine=np.zeros(len(f),'f4')
    pairs={k:[] for k in ('cosine','furthest_rank')}
    for a,size in zip(st,n):
        sl=slice(a,a+size)
        j=known[int(f[a])]
        v=data.items.numpy()[ix[sl]].astype('f4')
        v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        h0=data.history_offsets[j]
        h1=min(h0+16,data.history_offsets[j+1])
        h=data.history_items.numpy()[h0:h1].astype('f4')
        hn=np.linalg.norm(h,axis=1)
        h=h[hn>0]/hn[hn>0,None]
        if len(h):
            cosine[sl]=(v@h.T).max(1)
        for k in pairs:
            pairs[k].append(matching(v,cat[sl],i[sl],r[sl],k)+a)
    pairs={k:np.concatenate(v) for k,v in pairs.items()}
    CACHE.parent.mkdir(exist_ok=True,parents=True)
    np.savez(CACHE,feed=f,item=i,rank=r,**pairs)
    result={}
    for phase,m in waves.items():
        rr=np.full(len(f),-1,'i8');rr[m]=np.arange(int(m.sum()))
        selected={}
        for k,P in pairs.items():
            p=rr[P[m[P[:,0]]]]
            assert np.all(p>=0)
            selected[k]=summarize(f[m],y[m],r[m],cosine[m],p)
        # Match construction uses item ID for baseline ties. Report the exact
        # relevance-tie check on all affected candidates against the official baseline.
        baseline_rank=assess(b[m],f[m],i[m],y[m])['rank']
        selected['positive_rank_differences_from_official_tie_rule']=int(((y[m]>0)&(baseline_rank!=r[m])).sum())
        result[phase]=selected
    (HERE/'fixed-results.json').write_text(json.dumps(result,indent=2)+'\n')
    print({p: {k:v['oracle_delta'] for k,v in s.items() if isinstance(v,dict)} for p,s in result.items()})


if __name__=='__main__':main()
