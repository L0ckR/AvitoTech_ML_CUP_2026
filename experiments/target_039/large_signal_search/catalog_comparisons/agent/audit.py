"""Rebuild held menus and source triples from the published parquet and original vectors."""
import json
import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from ...sequential_transducer.data import ROOT,vectors
from ...sequential_transducer.stage import inventory
from ...audience_likelihood.stage import BANK
from .stage import WORK,HERE,NAMES,ar

def samples(split,needed):
    remain=set(map(int,needed));paths=inventory(split);fields=['feed_id','user_id','timestamp','item_id','category_id','item_id__embedding_idx']
    fields+=['pos','target'] if split=='train' else ['f1','f2','f3','f4','f5']
    for p in sorted((ROOT/split).glob('[0-9][0-9][0-9]')):
        hit=remain.intersection(ar(p,'feed').tolist())
        if hit:
            rows=(pl.scan_parquet(paths[int(p.name)]).filter(pl.col('feed_id').is_in(sorted(hit))).select(fields).collect())
            assert set(rows['feed_id'])==hit
            for r in rows.iter_rows(named=True):yield r
            remain-=hit
        if not remain:break
    assert not remain

def audit():
    rng=np.random.default_rng(563192);pack=np.load(WORK/'groups.npz');off=pack['offset'];grid=pack['groups'];edge=pack['edges'];f=pack['f']
    select=np.unique(np.concatenate([rng.choice(np.flatnonzero(edge[:,j]>0),min(10,(edge[:,j]>0).sum()),replace=False) for j in (0,2,4,6,8,9)]))
    feedidx={int(f[off[j]]):j for j in select};vv=vectors('val');checked=0
    for r in samples('val',feedidx):
        j=feedidx[r['feed_id']];s,e=off[j:j+2];o=np.argsort(r['item_id']);c=np.asarray(r['category_id'])[o]
        ii=np.asarray(r['item_id'])[o];idx=np.asarray(r['item_id__embedding_idx'])[o];vec=np.zeros((len(ii),128),'f8')
        ok=idx>=0;vec[ok]=vv[idx[ok]];norm=np.linalg.norm(vec,axis=1);known=norm>0
        u=vec/np.maximum(norm,1)[:,None];cos=u@u.T
        valid=(c[:,None]==c[None,:])&known[:,None]&known[None,:]&(ii[:,None]!=ii[None,:])
        x=np.column_stack([r['f'+str(n)] for n in range(1,6)])[o]
        masks=[valid&(cos>=t) for t in (.85,.90,.95,.97,.985,.995)]
        masks.append(valid&(vec[:,None,:]==vec[None,:,:]).all(2))
        for cols in ([1],[0,1,2],[0,1,2,3,4]):
            val=x[:,cols];masks.append(masks[2]&(val[:,None,:]==val[None,:,:]).all(2))
        for index,m in enumerate(masks):
            assert np.count_nonzero(np.triu(m,1))==edge[j,index]
            _,comp=connected_components(csr_matrix(m),directed=False)
            nz=grid[s:e,index]
            assert np.array_equal(comp[:,None]==comp[None,:],nz[:,None]==nz[None,:])
        checked+=1
    rs=ar(WORK,'market');sd=ar(BANK,'source-feed');uid=ar(BANK,'source-uid');ts=ar(BANK,'source-timestamp')
    ix=np.unique(np.r_[rng.choice(len(rs),32,replace=False),np.flatnonzero(rs[:,3]==rs[:,4])])
    wanted={}
    for r in rs[ix]:wanted.setdefault(int(sd[r[7]]),[]).append(r)
    trainvec=vectors('train');cosine_near=[];cosine_far=[]
    for row in samples('train',wanted):
        ids=np.asarray(row['item_id']);idx=np.asarray(row['item_id__embedding_idx']);y=np.asarray(row['target'])
        pos=np.asarray(row['pos']);c=np.asarray(row['category_id'])
        for r in wanted[row['feed_id']]:
            a=[np.flatnonzero(ids==v).item() for v in r[:3]]
            assert uid[r[7]]==row['user_id'] and ts[r[7]]==row['timestamp']
            assert len(set(c[a]))==1 and np.array_equal(y[a],[1,0,0])
            g=pos[a[1:]]-pos[a[0]]
            assert np.array_equal(np.abs(g),r[3:5]) and np.all((g>0)==r[8]) and np.all((np.abs(g)>0)&(np.abs(g)<=12))
            v=trainvec[idx[a]].astype('f8');v/=np.linalg.norm(v,axis=1,keepdims=True)
            one,two=v[1:]@v[0];assert one>=.95 and two<.85
            cosine_near.append(one);cosine_far.append(two)
    out=dict(menus_from_raw_parquet=checked,all_ten_component_assignments_and_edge_counts_identical=True,
             donor_triples_from_raw_parquet=len(cosine_near),verified_fields=['actual action','exact item IDs','category','known UID','snapshot time','signed position gap','both cosine values'],
             min_checked_near=float(min(cosine_near)),max_checked_distant=float(max(cosine_far)),seed=563192)
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':audit()
