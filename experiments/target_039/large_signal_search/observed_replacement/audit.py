"""Verify directed routes against the two actual source slates and audit future evidence per exact route."""
import json
import numpy as np
import polars as pl
from .stage import HERE,WORK,FILES
from ..market.graph import RAW_TRAIN,embeddings

def main():
    e=pl.read_parquet(WORK/'events.parquet').filter(pl.col('age_order')&(pl.col('vis_a')>0)&(pl.col('vis_b')>0))
    key=(e['old'].to_numpy().astype('u8')<<32)|e['new'].to_numpy().astype('u8')
    ix=np.lexsort((e['uid'].to_numpy(),e['day'].to_numpy(),key));key=key[ix]
    st=np.r_[0,np.flatnonzero(key[1:]!=key[:-1])+1];n=np.diff(np.r_[st,len(key)])
    dt=e['day'].to_numpy();a=e['a'].to_numpy();b=e['b'].to_numpy();earlier=[];later=[]
    for low,nn in zip(st[n>1],n[n>1]):
        g=ix[low:low+nn]
        # One later independent buyer per exact route, separated by at least one complete calendar day.
        past=g[dt[g]<=dt[g[-1]]-2]
        if len(past):
            earlier.append(past[-1]);later.append(g[-1])
    er,te=np.array(earlier),np.array(later)
    assert np.all(dt[te]>=dt[er]+2) and np.all(e['uid'].to_numpy()[er]!=e['uid'].to_numpy()[te])
    out={'routes_with_chronological_future_observation':len(te),'with_prior_A_selected':int(a[er].sum()),
         'with_prior_A_and_B_selected':int((a[er]*b[er]).sum()),'later_B_selected':int(b[te].sum()),
         'later_B_selected_if_prior_both':int(b[te][a[er]*b[er]>0].sum())}
    h=pl.read_parquet(WORK/'transitions.parquet')
    chosen=e.sample(n=96,seed=542543)
    idx=chosen['ix'].to_numpy()
    u=h[idx];wanted=np.r_[u['prior_feed'],u['feed_id']]
    fields=['item_id','item_id__embedding_idx','target','pos','category_id']
    raw=pl.scan_parquet(FILES).filter(pl.col('feed_id').is_in(wanted)).select('feed_id','user_id','timestamp',*fields).collect()
    assert raw.height==len(np.unique(wanted))
    docs={r['feed_id']:r for r in raw.iter_rows(named=True)}
    em=embeddings(RAW_TRAIN)
    for r,p in zip(chosen.iter_rows(named=True),u.iter_rows(named=True)):
        v,w=docs[p['prior_feed']],docs[p['feed_id']];aa,bb=r['old'],r['new']
        assert v['user_id']==w['user_id']==r['uid'] and v['timestamp']<w['timestamp']
        assert v['item_id'].count(aa)==w['item_id'].count(bb)==1 and aa not in w['item_id'] and bb not in v['item_id']
        i,j=v['item_id'].index(aa),w['item_id'].index(bb)
        assert (v['pos'][i],w['pos'][j],v['target'][i],w['target'][j])==(r['pos_a'],r['pos_b'],r['a'],r['b'])
        assert v['category_id'][i]==w['category_id'][j]
        x=em[v['item_id__embedding_idx'][i]].astype(float);y=em[w['item_id__embedding_idx'][j]].astype(float)
        np.testing.assert_allclose(x@y/np.linalg.norm(x)/np.linalg.norm(y),r['cos'],rtol=0,atol=5e-8)
        ct=lambda z:{m for m in z if m>0 and z.count(m)==1}
        assert len(ct(v['item_id'])&ct(w['item_id']))==r['anchors']
    result=dict(chosen_routes=len(chosen),verified_raw_menus=raw.height,future_routes=out)
    print(result,flush=True);(HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
