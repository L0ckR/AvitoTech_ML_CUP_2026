"""Recalculate neighbors, time restrictions and the actual contributed source outcomes."""
import json
import numpy as np
import polars as pl
from .stage import WORK,HERE,half,FILES,VFILES,KEY,ID
from .offers import NEIGH,OFFER


def main():
    rng=np.random.default_rng(187537)
    q=pl.read_parquet(WORK/'query.parquet')
    docs=pl.read_parquet(WORK/'donors.parquet').sort('doc')
    assert docs['timestamp'].max()<q['timestamp'].min()
    assert not np.intersect1d(docs['user_id'],q.filter(pl.col('user_id')>0)['user_id']).size
    assert docs['user_id'].n_unique()==len(docs)
    lens=docs['size'].to_numpy().astype(float);terms=np.load(WORK/'terms.npy')
    edges=np.memmap(WORK/'edges.bin','i4',mode='r').reshape(-1,2)
    df=np.bincount(edges[:,0],minlength=len(terms))
    retained=df<=2000
    nei=np.fromfile(WORK/'neighbors.bin',dtype=NEIGH)
    ids=q[ID].to_numpy();groups=q['node'].to_numpy();qq=q['q'].to_numpy();nn=int(qq.max())+1
    ex=np.memmap(WORK/'offers.bin',OFFER,mode='r');offset=np.fromfile(WORK/'offsets.bin','i8')
    scores=np.memmap(WORK/'scores.bin','f4',mode='r').reshape(len(q),2,4)
    multiple=np.unique(nei['q'][nei['arm']==0]);lo=np.searchsorted(qq,np.arange(nn));hi=np.r_[lo[1:],len(q)]
    chosen=rng.choice(multiple,44,replace=False)
    max_error=0.;nchecked=0;source_docs=[]
    for index,query in enumerate(chosen):
        input_ids=ids[lo[query]:hi[query]]
        take=nei[nei['q']==query]
        target_half=index%2
        source_ids=np.unique(input_ids[(input_ids>0)&(half(input_ids)!=target_half)])
        hits=take[take['half']==target_half]
        if index<6:
            # Reverse search in raw term/doc edges for six independent half-slates.
            tk=np.searchsorted(terms,source_ids);tk=tk[retained[tk]]
            filtered=edges[np.isin(edges[:,0],tk)]
            count=np.bincount(filtered[:,1],minlength=len(docs))
            idf=np.log((len(docs)+1)/(df[filtered[:,0]]+1))
            weight=np.bincount(filtered[:,1],weights=idf,minlength=len(docs))*np.sqrt(count)/lens**.35
            for arm,condition in [(0,count>=2),(1,count==1)]:
                picked=hits[hits['arm']==arm]
                assert len(picked)==min(32,int(condition.sum()))
                if len(picked):
                    assert np.all(condition[picked['doc']]) and np.array_equal(count[picked['doc']],picked['hits'])
                    best=np.sort(weight[condition])[-len(picked):]
                    np.testing.assert_allclose(best,np.sort(picked['weight']),rtol=2e-6,atol=1e-5)
        candidates=np.flatnonzero(half(input_ids)==target_half)
        if not len(candidates):continue
        row=lo[query]+rng.choice(candidates)
        for arm in [0,1]:
            rec=hits[hits['arm']==arm];expected=np.zeros(4)
            for d in rec:
                doc=d['doc'];s=ex[offset[doc]:offset[doc+1]]
                assert np.all(s['doc']==doc)
                include=(s['item']>0)&((s['flags']&1)==target_half)&(s['node']==groups[row])&(s['node']>=0)&~np.isin(s['item'],input_ids)
                y=(s['flags']>>1)&1;rot=(s['flags']>>2)&1
                assert y.sum()==rot.sum()
                expected+=(d['weight']/rec['weight'].max())*np.array([s['expected'][include].astype(float).sum()/s['expected'].astype(float).sum(),
                    y[include].sum()/max(1,y.sum()),rot[include].sum()/max(1,y.sum()),include.sum()])
            max_error=max(max_error,float(np.abs(expected-scores[row,arm]).max()))
            np.testing.assert_allclose(expected,scores[row,arm],atol=4e-5,rtol=4e-5)
            nchecked+=1
        if len(hits):source_docs.append(int(hits['doc'][0]))
    # Verify all source item IDs and actual clicks independently from original parquet files.
    sample=docs.filter(pl.col('doc').is_in(pl.Series(np.unique(source_docs)).implode()))
    raw=(pl.scan_parquet(FILES).select(KEY,ID,'pos','target').filter(pl.col(KEY).is_in(sample[KEY].implode()))
         .collect().join(sample.select(KEY,'doc'),on=KEY,validate='1:1').explode(ID,'pos','target').sort('doc','pos',ID))
    for k,frame in raw.partition_by('doc',as_dict=True).items():
        d=int(k[0]);s=ex[offset[d]:offset[d+1]]
        np.testing.assert_array_equal(frame[ID].to_numpy(),s['item'])
        np.testing.assert_array_equal(frame['target'].to_numpy(),s['flags']>>1&1)
    result=dict(independent_full_bank_neighbor_search=6,raw_donor_displays=len(sample),raw_candidates_verified=len(raw),
                signals_replayed=nchecked,max_absolute_rounding_difference=max_error,user_overlap=0,
                max_bank_ts=int(docs['timestamp'].max()),min_query_ts=int(q['timestamp'].min()))
    (HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
