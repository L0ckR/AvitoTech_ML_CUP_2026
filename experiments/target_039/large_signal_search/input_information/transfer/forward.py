"""Create candidate-blind, event-aligned previous source assignments for frozen r02."""
import argparse
import json
import os
import numpy as np
import polars as pl
from .stage import WORK
from ...sequential_transducer.data import RAW


def main(split):
    width=256
    folder=WORK/f'forward-{split}'
    folder.mkdir(exist_ok=True,parents=True)
    paths=sorted((RAW[split]/'impressions').glob('*.parquet'))
    feed=pl.scan_parquet(paths).select('feed_id').sort('feed_id').collect()['feed_id'].to_numpy()
    assert len(feed)==len(np.unique(feed))
    matrices={}
    for name in ('source','type','real','sham','real_pos','sham_pos'):
        position=name.endswith('_pos')
        matrices[name]=np.full((len(feed),width),-1 if position else 0,'i2' if position else 'i1')
    length=np.full(len(feed),-1,'i2')
    cols=['history__item_id','history__category_id','history__event_type','history__event_source']
    for path in paths:
        batch=pl.read_parquet(path,columns=['feed_id',*cols]).select('feed_id',pl.col(cols).list.head(width))
        for f,*arrays in batch.iter_rows():
            i=np.searchsorted(feed,f);assert length[i]==-1
            ids,cat,kind,source=map(np.asarray,arrays);n=len(ids);length[i]=n
            assert max(map(len,arrays))==min(map(len,arrays))
            matrices['source'][i,:n]=source
            matrices['type'][i,:n]=kind
            # Nearest previous nonzero source per exact ID, in linear time.
            older={};real_pos=matrices['real_pos'][i]
            for p in range(n-1,-1,-1):
                j=int(ids[p])
                if j>0 and j in older:
                    real_pos[p]=older[j]
                if j>0 and source[p]>0:older[j]=p
            p=np.flatnonzero(real_pos[:n]>=0)
            if not len(p):continue
            q=real_pos[p].astype('i4')
            matrices['real'][i,p]=source[q]
            positions=np.arange(n)
            matches=((positions>p[:,None]) & (source>0) & (ids>0) &
                     (ids!=ids[p,None]) & (cat==cat[q,None]) & (kind==kind[q,None]))
            ok=matches.any(axis=1)
            p,q,matches=p[ok],q[ok],matches[ok]
            r=np.where(matches,abs(q[:,None]-positions),2*width).argmin(axis=1)
            matrices['sham_pos'][i,p]=r
            matrices['sham'][i,p]=source[r]
    assert (length>=0).all()
    store={'feed':feed,'length':length,**matrices}
    for name,m in store.items():np.save(folder/f'{name}.npy',m)
    real=matrices['real_pos']>=0;both=matrices['sham_pos']>=0
    assert (real|~both).all()
    stat={'split':split,'width':width,'feeds':len(feed),'events':int(length.sum()),
          'q_support':int(real.sum()),'q_and_matched_support':int(both.sum()),
          'matched_original_zero':int((both&(matrices['source']==0)).sum()),
          'matched_zero_variable_type':int((both&(matrices['source']==0)&np.isin(matrices['type'],[1,4,7])).sum())}
    tmp=folder/'ready.part';tmp.write_text(json.dumps(stat,indent=2)+'\n');os.replace(tmp,folder/'ready.json')
    print(stat,flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('split',choices=['val','test'])
    main(arg.parse_args().split)
