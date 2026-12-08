import argparse
from pathlib import Path
import numpy as np
import polars as pl
from .data import WORK,HERE,Codebook,TRAIN
from ..conditional_audience.data import FILES,VAL,TEST
from ..market.graph import RAW_VAL
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.release import apply
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.data import HERE as EXACT
import json
C=['item_id','item_id__embedding_idx','category_id',*[f'f{k}' for k in range(1,6)]]
H=['history__item_id','history__item_id__embedding_idx','history__category_id','history__event_type','history__event_source']
def current():
    raw,fit,_,bases,_=baselines();keys,old,new=arrays('val')
    assert keys.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    return raw.select('feed_id','item_id'),apply(bases['choice_release'],old,new,raw['feed_id'].to_numpy(),json.loads((EXACT/'submission.json').read_text())['calibration'])
def pack(name):
    from contextlib import ExitStack
    dest=WORK/name;dest.mkdir(exist_ok=True,parents=True)
    source=name=='source'; book=Codebook(TRAIN if source else (RAW_VAL if name=='val' else TEST.parent))
    if source:
        book.cache=np.load(WORK/'sid.npy')
        trials=pl.read_parquet(WORK/'trials.parquet');needed=trials['feed_id'].unique().implode()
        paths=FILES
    else:
        paths=sorted((VAL if name=='val' else TEST).glob('*.parquet'))
        if name=='val':key,b=current()
        else:
            got=pl.read_parquet(EXACT/'submission-choice-covisits-two-periods.parquet').sort('feed_id','item_id');key=got.select('feed_id','item_id');b=got['score'].to_numpy()
        lookup=key.with_columns(pl.Series('base',b))
    metas=[];visits=[]
    with ExitStack() as stack:
        fp={k:stack.enter_context((dest/(k+'.bin')).open('wb')) for k in ('items','history','user')}
        for p in paths:
            scan=pl.scan_parquet(p).select('feed_id','user_id','timestamp','user_embedding',*C,*H)
            if source:scan=scan.filter(pl.col('feed_id').is_in(needed))
            d=scan.collect().sort('feed_id')
            if not len(d):continue
            items=d.select('feed_id',*C).explode(C)
            h=(d.select('feed_id',*H).explode(H).filter(pl.col(H[0])>0).unique(['feed_id',H[0]],keep='first',maintain_order=True))
            hidx=h[H[1]].to_numpy();hc=h[H[2]].to_numpy();hn=book.nodes(hidx,hc)
            xh=h.with_columns(pl.Series('node',hn)).select(H[1],H[2],'node',H[3],H[4]).fill_null(-1).to_numpy().astype('i4')
            xh.tofile(fp['history'])
            node=book.nodes(items[C[1]].to_numpy(),items[C[2]].to_numpy())
            item=np.empty(len(items),dtype=[('ix','i4'),('node','i4'),('f','f4',(5,))]);item['ix']=items[C[1]];item['node']=node
            item['f']=np.nan_to_num(items.select(C[3:]).to_numpy(),nan=.5)
            item.tofile(fp['items'])
            d['user_embedding'].explode().to_numpy().astype('i1').reshape(-1,128).tofile(fp['user'])
            top=(h.group_by('feed_id',H[2]).len().sort(['feed_id','len',H[2]],descending=[False,True,False]).unique('feed_id',keep='first',maintain_order=True)
                  .select('feed_id',pl.col(H[2]).alias('topcat')))
            meta=(d.select('feed_id','user_id','timestamp',pl.col(C[0]).list.len().cast(pl.Int32).alias('n'))
                  .join(h.group_by('feed_id').len().rename({'len':'h'}),on='feed_id',how='left',maintain_order='left')
                  .join(top,on='feed_id',how='left',maintain_order='left').with_columns(pl.col('h').fill_null(0),pl.col('topcat').fill_null(-1)))
            metas.append(meta)
            if not source:visits.append(items.select('feed_id','item_id').with_columns(pl.Series('node',node)))
    meta=pl.concat(metas).with_row_index('q');meta.write_parquet(dest/'meta.parquet')
    q=meta['q'].to_numpy().astype('i4');u=meta['user_id'].to_numpy();ts=meta['timestamp'].to_numpy()
    h=meta['h'].to_numpy();top=meta['topcat'].to_numpy().astype('i4')
    buckets=np.digitize(h,[8,24,48,96,160,220]);perm=np.lexsort((q,ts,buckets,top));previous=np.full(len(q),-1,'i4')
    for bucket in np.unique(top*16+buckets):
        rows=perm[(top*16+buckets)[perm]==bucket]
        for j in range(1,len(rows)):
            me=rows[j];other=j-1
            while other>=0 and (ts[rows[other]]>=ts[me] or (u[me]>0 and u[rows[other]]==u[me])):other-=1
            if other>=0:previous[me]=rows[other]
    ok=previous>=0
    assert np.all(ts[previous[ok]]<ts[ok])
    np.column_stack((meta['n'],h,previous)).astype('i4').tofile(dest/'meta.bin')
    if source:
        look=trials.join(meta.select('feed_id','q'),on='feed_id',validate='m:1').sort('q','outer','inner')
        look.select('q','outer','inner').to_numpy().astype('i4').tofile(dest/'pairs.bin')
        look.write_parquet(dest/'pairs.parquet')
    else:
        rows=pl.concat(visits).sort('feed_id','item_id').join(meta.select('feed_id','q'),on='feed_id',validate='m:1',maintain_order='left')
        assert rows.select('feed_id','item_id').cast(key.schema).equals(key)
        rows=rows.with_columns(pl.Series('base',b));rows.write_parquet(dest/'rows.parquet')
        distinct=rows.filter(pl.col('node')>=0).group_by('q','node').agg(pl.col('base').max().alias('best'),pl.col('item_id').min().alias('tie'))
        ref=distinct.sort('q','best','tie','node',descending=[False,True,False,False]).unique('q',keep='first',maintain_order=True).select('q',pl.col('node').alias('inner'))
        qp=distinct.select('q',pl.col('node').alias('outer')).join(ref,on='q').filter(pl.col('outer')!=pl.col('inner')).sort('q','outer')
        qp.to_numpy().astype('i4').tofile(dest/'pairs.bin');qp.write_parquet(dest/'pairs.parquet')
    print(name,'feeds',len(meta),'historical matched controls',int(ok.sum()),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('split',choices=['val','test','source']);pack(ap.parse_args().split)
