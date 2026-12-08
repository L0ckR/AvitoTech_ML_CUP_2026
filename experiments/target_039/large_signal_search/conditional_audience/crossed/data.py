"""For matched exposures of an item, find the two actual within-person choices from the same raw slates."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..data import WORK,FILES

HERE=Path(__file__).resolve().parent
ROOT=WORK/'crossed'
def main():
    ROOT.mkdir(exist_ok=True)
    ro=pl.read_parquet(WORK/'roster.parquet');pairs=pl.read_parquet(WORK/'pairs.parquet').with_row_index('pair')
    P=pairs['positive'].to_numpy();N=pairs['negative'].to_numpy()
    ii=pairs['item_id'].to_numpy();cat=pairs['category_id'].to_numpy()
    allq=np.r_[P,N];order=np.argsort(allq,kind='stable');ptr=np.r_[0,np.bincount(allq,minlength=len(ro)).cumsum()]
    keys=ro['feed_id'].to_numpy();out=np.full((len(pairs),2,5),-1,'i4')
    # Save item-specific public features for the candidate and the observed alternative at that user.
    features=np.full((len(pairs),2,2,5),np.nan,'f4')
    itemcols=['item_id','item_id__embedding_idx','category_id','pos','target',*[f'f{k}' for k in range(1,6)]]
    wanted=pl.Series('key',keys[np.unique(allq)]).implode()
    for path in FILES:
        d=pl.scan_parquet(path).select('feed_id',*itemcols).filter(pl.col('feed_id').is_in(wanted)).collect()
        if not len(d):continue
        a={k:d[k].explode().to_numpy() for k in itemcols};sizes=d['item_id'].list.len().to_numpy().astype('i8')
        starts=np.r_[0,np.cumsum(sizes)[:-1]];docs=np.searchsorted(keys,d['feed_id'].to_numpy())
        assert np.array_equal(keys[docs],d['feed_id'].to_numpy())
        for row,st,n in zip(docs,starts,sizes):
            s=slice(st,st+n);sid=a['item_id'][s];yy=a['target'][s];cc=a['category_id'][s];pos=a['pos'][s];ix=a['item_id__embedding_idx'][s]
            last=pos[yy>0].max()
            for index in order[ptr[row]:ptr[row+1]]:
                p=index%len(pairs);side=int(index>=len(pairs))
                aq=np.flatnonzero((sid==ii[p])&(yy==1-side))
                if not len(aq):continue
                a0=aq[0];delta=np.abs(pos-pos[a0])
                # The negative alternative must occur before a farther positive. The positive is observed.
                possible=np.flatnonzero((yy==side)&(sid>0)&(sid!=ii[p])&(ix>=0)&(delta<=10)&(delta>0)&((side==1)|(pos<last)))
                if not len(possible):continue
                r=possible[np.lexsort((sid[possible],delta[possible],cc[possible]!=cc[a0]))[0]]
                out[p,side]=[sid[r],ix[r],cc[r],pos[r],pos[a0]]
                for j,x in enumerate([a0,r]):features[p,side,j]=[a[f'f{k}'][st+x] for k in range(1,6)]
    np.save(ROOT/'offers.npy',out);np.save(ROOT/'fields.npy',features)
    have=out[:,:,0]>0
    notes={k:dict(pairs=int(m.sum()),positive_buyer_alternative=int(have[m,0].sum()),negative_buyer_choice=int(have[m,1].sum()),
                  both=int(have[m].all(1).sum()),both_same_cat=int((have[m].all(1)&(out[m,:,2]==cat[m,None]).all(1)).sum()))
           for k,m in [('early',pairs['split'].to_numpy()=='early'),('late',pairs['split'].to_numpy()=='late')]}
    (HERE/'data.json').write_text(json.dumps(notes,indent=2)+'\n');print(notes,flush=True)
if __name__=='__main__':main()
