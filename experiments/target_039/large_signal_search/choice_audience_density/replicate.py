"""Check reproducibility of the target with eight independent historical buyers per observed pair."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,ARCH
from ..conditional_audience.fit import unit
def main():
    p=pl.read_parquet(ARCH/'pairs.parquet');ro=pl.read_parquet(ARCH/'roster.parquet')
    group=ro['user_id'].hash(seed=619326).to_numpy()%4
    users=np.load(ARCH/'buyers.npy',mmap_mode='r');ts=ro['timestamp'].to_numpy()
    out={}
    for w in ['early','late']:
        bank=pl.read_parquet(WORK/f'{w}-bank.parquet');d=p.filter(pl.col('split')==w);a,b=d['positive'].to_numpy(),d['negative'].to_numpy()
        d=(d.filter(pl.Series((group[a]!=0)&(group[b]!=0))).select('item_id','positive','negative',pl.max_horizontal('positive_t','negative_t').alias('available'))
            .join(bank.select('item_id','w',pl.col('positive').alias('origpos'),pl.col('negative').alias('origneg')),on='item_id')
            .filter((pl.col('positive')!=pl.col('origpos'))&(pl.col('negative')!=pl.col('origneg'))&(pl.col('positive')!=pl.col('origneg'))&(pl.col('negative')!=pl.col('origpos')))
            .sort('item_id','available').unique('item_id',keep='first',maintain_order=True))
        N=len(bank);pn=np.zeros((N,4),'i4');pn[:,:2]=bank.select('positive','negative').to_numpy()
        available=np.full(N,2**31-1,'i8');idx=d['w'].to_numpy();pn[idx,2:]=d.select('positive','negative').to_numpy();available[idx]=d['available'].to_numpy()
        e=pl.read_parquet(WORK/f'{w}-source.parquet');a,b=e['w'].to_numpy(),e['w_b'].to_numpy()
        ok=ts[e['doc'].to_numpy()]>np.maximum(available[a],available[b])
        e=e.filter(pl.Series(ok));a,b=e['w'].to_numpy(),e['w_b'].to_numpy()
        si=np.sort(np.concatenate((pn[a],pn[b]),axis=1),axis=1);e=e.filter(pl.Series(np.all(np.diff(si,axis=1)>0,axis=1))).unique(['w','w_b'],maintain_order=True)
        a,b=e['w'].to_numpy(),e['w_b'].to_numpy()
        valid=np.all(np.any(users[pn[a]]!=0,axis=2),axis=1)&np.all(np.any(users[pn[b]]!=0,axis=2),axis=1)
        a=a[valid];b=b[valid]
        ans={}
        for tag,sgn in [('choice',-1),('exposure',1)]:
            vals=[]
            for j in (0,2):
                x=unit(users[pn[a,j]])+sgn*unit(users[pn[a,j+1]]);y=unit(users[pn[b,j]])+sgn*unit(users[pn[b,j+1]])
                vals.append((x*y).sum(1))
            s,t=vals
            ans[tag]=dict(correlation=float(np.corrcoef(s,t)[0,1]),median_split_sign_agreement=float(((s>np.median(s))==(t>np.median(t))).mean()))
        ans['unique_twin_pairs']=len(a);out[w]=ans
    (HERE/'replication.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
