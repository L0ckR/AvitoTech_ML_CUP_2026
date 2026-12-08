"""Pack prior risk sets and randomize outcomes within exact listing and source position."""
import json
import sys
from pathlib import Path
import numpy as np
import polars as pl
from ..data import WORK as EXACT,SHARED,FILES,KEY,ID

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-exact-covisits-exposures')

def main():
    WORK.mkdir(exist_ok=True)
    lookup=np.load(EXACT/'terms.npy')
    maxid=len(np.load('/tmp/avito-cross-category-audience/counts.npy',mmap_mode='r'))
    terms=np.full(max(maxid,int(lookup.max())+1),-1,'i4');terms[lookup]=np.arange(len(lookup),dtype='i4')
    # Only query candidates need donor impressions; donor histories still use all history terms.
    query=np.memmap(EXACT/'query.bin',dtype='i4',mode='r').reshape(-1,2)
    wanted=np.zeros(len(lookup),'?');wanted[query[:,1].clip(0)]=1
    keys=pl.read_parquet(SHARED/'donors.parquet').sort('doc')[KEY].to_numpy()
    total=0;npos=0
    with (WORK/'raw.bin').open('wb') as handle:
        for j,p in enumerate(FILES):
            df=pl.read_parquet(p,columns=[KEY,ID,'pos','target'])
            f=df[KEY].to_numpy();doc=np.searchsorted(keys,f);valid=keys[doc.clip(max=len(keys)-1)]==f
            x=(df.with_columns(pl.Series('doc',doc.astype('i4'))).filter(pl.Series(valid))
               .select('doc',ID,'pos','target').explode(ID,'pos','target')
               .with_columns(pl.when(pl.col('target')>0).then(pl.col('pos')).max().over('doc').alias('last'))
               .filter((pl.col('pos')<=pl.col('last'))&(pl.col(ID)>0)&(pl.col(ID)<len(terms))))
            ids=terms[x[ID].to_numpy()]
            use=(ids>=0)&wanted[ids.clip(0)]
            x=(x.with_columns(pl.Series('term',ids)).filter(pl.Series(use)).group_by('doc','term')
               .agg(pl.col('target').max(),pl.col('pos').min(),pl.len().alias('n')).filter(pl.col('n')==1))
            band=np.digitize(x['pos'],[2,5,12,24,48,96,180])
            np.column_stack((x['term'],x['doc'],band+8*x['target'].to_numpy().astype('i4'))).astype('i4').tofile(handle)
            total+=len(x);npos+=x['target'].sum()
            if (j+1)%128==0:print(j+1,total,npos,flush=True)
    rotate()


def rotate():
    raw=np.fromfile(WORK/'raw.bin',dtype='i4').reshape(-1,3)
    cell=raw[:,0].astype('i8')*8+(raw[:,2]%8)
    order=np.lexsort((raw[:,1],cell));grp=cell[order];block=np.r_[0,np.flatnonzero(np.diff(grp))+1,len(grp)]
    begin=block[:-1];sizes=np.diff(block)
    y=(raw[order,2]>=8).astype('i4');yy=y.sum()
    rng=np.random.default_rng(943723)
    shift=1+(rng.random(len(sizes))*np.maximum(sizes-1,1)).astype('i4')
    j=np.arange(len(order))-np.repeat(begin,sizes)
    nxt=np.repeat(begin,sizes)+(j+np.repeat(shift,sizes))%np.repeat(sizes,sizes)
    matched=y[nxt]; assert yy==matched.sum()
    # Baseline event probability for each cell, smoothed to pooled rate of its position band.
    band=grp%8;freq=np.bincount(band,weights=y)/np.bincount(band)
    prior=(np.add.reduceat(y,begin)+12*freq[band[begin]])/(sizes+12)
    pack=np.column_stack((raw[order,:2],y+2*matched,(np.repeat(prior,sizes)*1e6).round().astype('i4'))).astype('i4')
    pack.tofile(WORK/'exposures.bin')
    receipt=dict(observations=len(pack),positive=int(yy),changed_outcomes=int((y!=matched).sum()),exact_position_strata=len(sizes))
    (HERE/'source.json').write_text(json.dumps(receipt,indent=2)+'\n');print(receipt,flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['rotate']:rotate()
    else:main()
