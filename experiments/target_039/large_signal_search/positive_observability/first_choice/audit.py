"""Re-read original uncompressed lists to verify first action and ordering of multi-positive alternatives."""
import numpy as np
import polars as pl
from ..data.stage import WORK as ORIGIN,HIST
from ..data.raw_replay import alignment
from ...sequential_transducer.stage import inventory
from .roster import WORK,write


def main():
    r=dict(np.load(WORK/'roster.npz'));rs=dict(np.load(ORIGIN/'roster.npz'));start=rs['starts']
    rng=np.random.default_rng(441193);choices=set()
    for split in (1,2):
        for q in (r['first']==r['top'],r['first']!=r['top'],r['first']==r['terminal'],r['strict']==1,
                 (r['match_code']!=0)&(r['match_cat']!=0)&(r['match_pos_gap']<=10),r['shuffled']!=r['first']):
            ids=np.flatnonzero((r['split']==split)&q);choices.update(rng.choice(ids,6,replace=False))
    selected=np.array(sorted(choices));g=start[r['part'][selected]]+r['menu'][selected];s=rs['succ'][g];assert (s>=0).all()
    gids=np.unique(np.r_[g,s]);parts=np.unique(np.searchsorted(start[1:],gids,side='right'));f=rs['f'][gids]
    paths=inventory('train')
    frame=(pl.scan_parquet([str(paths[p]) for p in parts]).select('feed_id','user_id','timestamp','item_id','target','category_id','pos',*HIST)
           .filter(pl.col('feed_id').is_in(pl.Series(f,dtype=pl.Int32).implode())).collect())
    raw={row['feed_id']:row for row in frame.to_dicts()};examined=0
    for j,a,b in zip(selected,g,s):
        u,v=raw[rs['f'][a]],raw[rs['f'][b]]
        assert u['user_id']==v['user_id']==r['uid'][j] and v['timestamp']-u['timestamp']==r['gap'][j]
        old,new=[list(zip(*(x[k] for k in HIST))) for x in (u,v)]
        st,added,sh=alignment(old,new,True);assert st==1
        pos=np.asarray(u['pos']);item=np.asarray(u['item_id']);y=np.asarray(u['target']);cs=np.asarray(u['category_id'])
        first=r['first'][j];token=new[added-1]; assert token==(item[first],cs[first],r['future_type'][j],r['future_source'][j])
        assert (item==token[0]).sum()==1 and y[first]==1
        assert sum(x[0]==token[0] for x in new[:added])==1 and not any(x[0]==token[0] for x in old+new[added+sh:])
        rr=np.flatnonzero(y);rr=rr[np.argsort(pos[rr],kind='stable')]
        lo,hi=r['positive_offset'][j:j+2];np.testing.assert_array_equal(rr,r['positive_slots'][lo:hi])
        assert np.all(y[[r[k][j] for k in ('first','ordinary','top','terminal','matched','shuffled')]]==1)
        assert (rr[0],rr[-1])==(r['top'][j],r['terminal'][j]) and (y==0)[cs==cs[first]].sum()>=3
        if r['match_code'][j]:
            other=r['matched'][j];ws=[x for x in new[:added] if x[0]==item[other]];assert len(ws)==1 and ws[0][2:]==token[2:]
        examined+=len(y)
    write('raw-audit',dict(cases=len(selected),raw_menus=len(raw),raw_shards=len(parts),candidate_rows=examined,errors=0))
if __name__=='__main__':main()
