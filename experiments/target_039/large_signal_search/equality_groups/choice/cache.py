"""Prepare graph-independent listing identities and content similarities for actual logged choices."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ...choice_expert import data as source
from ...market.graph import RAW_TRAIN,RAW_VAL,ROSTER,embeddings

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-entity-choice')
WIDTH=8
HIST=32


def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-6)


def vectors(idx,emb):
    x=emb[idx.clip(0)].astype(np.float32)
    x[idx<0]=0
    return norm(x)


def history(df):
    cols=['feed_id','history__item_id']
    h=(df.select(cols).explode('history__item_id').filter(pl.col('history__item_id')>0)
       .unique(cols,keep='first',maintain_order=True).group_by('feed_id',maintain_order=True).head(HIST)
       .with_columns((pl.col('feed_id').cum_count().over('feed_id')-1).alias('rank')))
    hist=np.zeros((len(df),HIST),np.int32)
    f=df['feed_id'].to_numpy()
    hist[np.searchsorted(f,h['feed_id'].to_numpy()),h['rank'].to_numpy()]=h['history__item_id'].to_numpy()
    return hist


def prod_ids(train):
    out=np.zeros_like(train['cand_idx'],np.int32)
    h=np.zeros_like(train['hist_idx'],np.int32)
    files=sorted(json.loads(ROSTER.read_text()).values())
    for p in files:
        raw=pl.read_parquet(p,columns=['feed_id','item_id','pos','item_id__embedding_idx','target','history__item_id']).sort('feed_id')
        feed=raw['feed_id'].to_numpy()
        ix=np.searchsorted(train['feed'],feed).clip(max=len(train['feed'])-1)
        use=train['feed'][ix]==feed
        ix=ix[use]; raw=raw.filter(use); f=feed[use]
        h[ix]=history(raw)
        mask=train['mask'][ix]
        a,b=np.nonzero(mask)
        selected=pl.DataFrame({'feed_id':f[a],'col':b,'pos':train['slot'][ix[a],b],
                               'item_id__embedding_idx':train['cand_idx'][ix[a],b],'target':train['target'][ix[a],b]})
        rawitems=(raw.select('feed_id','item_id','pos','item_id__embedding_idx','target')
                  .explode('item_id','pos','item_id__embedding_idx','target'))
        selected=selected.join(rawitems,on=['feed_id','pos','item_id__embedding_idx','target']).unique(['feed_id','col'])
        assert len(selected)==int(mask.sum())
        out[ix[np.searchsorted(f,selected['feed_id'].to_numpy())],selected['col'].to_numpy()]=selected['item_id'].to_numpy()
    assert (out[train['mask']]>0).all()
    return out,h


def content(data,root,flat):
    emb=embeddings(root)
    u=norm(data['user'].astype(np.float32))
    if flat:
        off=data['offset']
        cs=np.empty((off[-1],HIST),np.float16); us=np.empty(off[-1],np.float16)
        for i,(a,b) in enumerate(zip(off,off[1:])):
            x=vectors(data['cand_idx'][a:b],emb)
            hx=vectors(data['hist_idx'][i],emb)
            cs[a:b]=x@hx.T; us[a:b]=x@u[i]
    else:
        cs=np.empty((*data['cand_idx'].shape,HIST),np.float16); us=np.empty_like(data['cand_idx'],np.float16)
        for a in range(0,len(u),768):
            s=slice(a,a+768)
            x=vectors(data['cand_idx'][s],emb); hx=vectors(data['hist_idx'][s],emb)
            cs[s]=x@hx.transpose(0,2,1);us[s]=np.einsum('bij,bj->bi',x,u[s])
    return cs,us


def main():
    WORK.mkdir(exist_ok=True)
    for split,root in [('val',RAW_VAL),('train',RAW_TRAIN)]:
        target=WORK/f'{split}_unchanging.npz'
        if target.exists(): continue
        with np.load(source.WORK/f'{split}.npz') as pack: data=dict(pack)
        if split=='train':
            it,hi=prod_ids(data)
        else:
            it=data['item']
            frame=pl.read_parquet(str(root/'impressions/*.parquet'),columns=['feed_id','history__item_id']).sort('feed_id')
            hi=history(frame)
        print('Listing IDs ready',split,flush=True)
        cos,us=content(data,root,split=='val')
        source.write(target,{'item':it,'hist_item':hi,'cos':cos,'u':us})
        print('Content similarities ready',split,flush=True)


if __name__=='__main__': main()
