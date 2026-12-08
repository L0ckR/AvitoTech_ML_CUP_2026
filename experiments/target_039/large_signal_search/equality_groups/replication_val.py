"""Measure direct train dictionary identity against unlabeled randomized-slate f2 equality."""
import json
import numpy as np
import polars as pl
from .rank import TABLE,CONF,lookup
from .replication import HERE,LOW,HIGH
from ..market.graph import RAW_VAL
from experiments.target_039.learner.fit import FIT_END,TUNE_END


def combinations(x):
    _,cnt=np.unique(x,return_counts=True)
    return int(cnt@(cnt-1)//2)


def observed(g,v,cat):
    gv=(g.astype(np.uint64)<<32)|v
    gc=(g.astype(np.uint64)<<8)|cat.astype(np.uint64)
    vc=(v.astype(np.uint64)<<8)|cat.astype(np.uint64)
    gvc=(gv<<8)|cat.astype(np.uint64) if g.max(initial=0)<(1<<24) else None
    gvc_count=combinations(gvc) if gvc is not None else combinations(np.unique(np.column_stack((g,v,cat)),axis=0,return_inverse=True)[1])
    gsum=combinations(g); vsum=combinations(v); both=combinations(gv)
    # all eligible unordered pairs, inferred-same pairs, true-same by f2, and both.
    same=np.array([combinations(cat),combinations(gc),combinations(vc),gvc_count],np.int64)
    all_pairs=np.array([len(v)*(len(v)-1)//2,gsum,vsum,both],np.int64)
    return np.concatenate((all_pairs,same,all_pairs-same))


def main(table=TABLE, output=HERE/'replication_val.json'):
    with np.load(table) as p:
        ids,group,conf=[p[k] for k in ('ids','group','confidence')]
    entities,degree=np.unique(group[(group>0)&(conf>=CONF)],return_counts=True)
    big=entities[np.argsort(-degree)[:10]]; single=int(big[0])
    out={'largest_entity_id':single,'largest_entity_size':int(degree.max()),'largest_10_sizes':np.sort(degree)[-10:][::-1].tolist(),
         'share_of_assigned_ids_in_largest':float(degree.max()/degree.sum()),'source':'only direct IDs and unclipped f2, no labels or in-feed imputation'}
    df=pl.read_parquet(str(RAW_VAL/'impressions/*.parquet'),columns=['feed_id','timestamp','item_id','f2','category_id']).sort('feed_id')
    lens=df['item_id'].list.len().to_numpy(); offsets=np.r_[0,np.cumsum(lens,dtype=np.int64)]
    f2=df['f2'].explode().to_numpy(); cat=df['category_id'].explode().to_numpy()
    assigned=lookup(df['item_id'].explode().to_numpy(),ids,group,conf)[0]
    phase=(df['timestamp'].to_numpy()>FIT_END).astype(int)+(df['timestamp'].to_numpy()>TUNE_END).astype(int)
    blocks=['all','largest','other_top_ten','outside_top_ten']
    stats=np.zeros((3,len(blocks),12),np.int64)
    for i,(a,b) in enumerate(zip(offsets,offsets[1:])):
        keep=(assigned[a:b]>0)&(f2[a:b]>LOW)&(f2[a:b]<HIGH)
        g=assigned[a:b][keep]; v=f2[a:b][keep].view(np.uint32); c=cat[a:b][keep]
        top=np.isin(g,big)
        for s,m in enumerate([np.ones(len(g),bool),g==single,top&(g!=single),~top]):
            if m.sum()>=2:
                stats[phase[i],s]+=observed(g[m],v[m],c[m])
    for phase,name in enumerate(['fit','early','late']):
        out[name]={}
        for j,sub in enumerate(blocks):
            out[name][sub]={}
            for l,typ in enumerate(['all','same_category','cross_category']):
                n,p,t,b=map(int,stats[phase,j,4*l:4*l+4])
                out[name][sub][typ]={'pairs':n,'same_dictionary_entity':p,'same_measurement':t,'both':b,
                                     'precision':b/p if p else None,'recall':b/t if t else None,
                                     'chance_same_measurement':t/n if n else None}
    output.write_text(json.dumps(out,indent=2)+'\n')
    print({k:out['late'][k]['all'] for k in blocks},flush=True)


if __name__=='__main__':
    main()
