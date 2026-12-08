"""Use the eight actual nearest competing listings and the candidate's buyer on the complete official slates."""
import numpy as np
import polars as pl
from .dataset import WORK,RAW_VAL,embeddings
from .swap import unit,competitor


def main():
    table=embeddings(RAW_VAL);weights=dict(np.load(WORK/'specific-weights.npz'));parts=[]
    for p in sorted((RAW_VAL/'impressions').glob('*.parquet')):
        d=pl.read_parquet(p,columns=['feed_id','item_id','target','item_id__embedding_idx','category_id','history__item_id__embedding_idx','user_embedding']);n=d['item_id'].list.len().to_numpy();off=np.r_[0,np.cumsum(n)];total=int(off[-1]);neighbor=np.full((total,8),-1,'i4');u=np.zeros((len(d),128),'i1');h=np.full((len(d),6),-1,'i4');cand=d['item_id__embedding_idx'].explode().to_numpy()
        for k,r in enumerate(d.iter_rows(named=True)):
            iv=np.asarray(r['item_id__embedding_idx']);ids=np.asarray(r['item_id']);cat=np.asarray(r['category_id']);v=unit(table[iv.clip(0)].astype('f4'));ss=v@v.T;allowed=(ids[:,None]!=ids[None])&(cat[:,None]==cat[None])&(iv[:,None]>=0)&(iv[None]>=0);ss[~allowed]=-2;top=np.argsort(-ss,axis=1,kind='stable')[:,:8];valid=np.take_along_axis(ss,top,axis=1)>-.5;neighbor[off[k]:off[k+1],:top.shape[1]]=np.where(valid,iv[top],-1);u[k]=r['user_embedding'];h[k,:min(6,len(r['history__item_id__embedding_idx']))]=r['history__item_id__embedding_idx'][:6]
        inp=dict(u=np.repeat(u,n,axis=0),hist=np.repeat(h,n,axis=0),cand=cand,nearest=neighbor);index=np.arange(total);c=competitor(inp,index,index,table);part=d.select('feed_id','item_id','target').explode('item_id','target').with_columns([pl.Series(k,(c@w).astype('f4')) for k,w in weights.items()]);parts.append(part)
    pl.concat(parts).write_parquet(WORK/'specific-val.parquet')

if __name__=='__main__':main()
