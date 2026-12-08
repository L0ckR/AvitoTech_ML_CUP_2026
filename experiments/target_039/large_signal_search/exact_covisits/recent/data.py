"""Most recent independent donor snapshots from the final three days of the train archive."""
import json
from pathlib import Path
import subprocess
import numpy as np
import polars as pl
from ..data import FILES,KEY,ID,HIST,SHARED
from ..release import features
from ...shared_assortment.stage import DONOR_END

WORK=Path('/tmp/avito-recent-witness')
HERE=Path(__file__).resolve().parent

def bank():
    WORK.mkdir(exist_ok=True)
    ids=pl.scan_parquet(str(features.VAL/'*.parquet')).select('user_id').filter(pl.col('user_id')>0).unique().collect()['user_id']
    ro=(pl.scan_parquet(FILES).select(KEY,'user_id','timestamp').filter((pl.col('user_id')>0)&(pl.col('timestamp')>=DONOR_END)&
           ~pl.col('user_id').is_in(ids.implode())).collect().sort('user_id','timestamp',KEY,descending=[False,True,False])
         .unique('user_id',keep='first',maintain_order=True).sort(KEY).with_row_index('doc'))
    assert ro['user_id'].n_unique()==len(ro) and not ro['user_id'].is_in(ids.implode()).any()
    ro.write_parquet(WORK/'donors.parquet')
    old=pl.read_parquet(SHARED/'donors.parquet')['user_id']
    overlap=ro['user_id'].is_in(old.implode()).sum()
    split_terms={k:np.load(base/'terms.npy') for k,base in features.OUT.items()}
    terms=np.unique(np.concatenate(list(split_terms.values())))
    np.save(WORK/'terms.npy',terms)
    keys=ro[KEY].to_numpy()
    lookup=np.full(max(112_000_000,terms[-1]+1),-1,'i4')
    lookup[terms]=np.arange(len(terms),dtype='i4')
    edges=[]
    for j,path in enumerate(FILES):
        raw=pl.read_parquet(path,columns=[KEY,HIST])
        fk=raw[KEY].to_numpy();ix=np.searchsorted(keys,fk);select=keys[ix.clip(max=len(keys)-1)]==fk
        rows=(raw.with_columns(pl.Series('doc',ix.astype('i4'))).filter(pl.Series(select)).select('doc',HIST).explode(HIST)
              .filter((pl.col(HIST)>0)&(pl.col(HIST)<len(lookup))))
        it=lookup[rows[HIST].to_numpy()];doc=rows['doc'].to_numpy();keep=it>=0
        packed=(it[keep].astype('u8')<<32)|doc[keep].astype('u8')
        edges.append(np.unique(packed))
    packed=np.concatenate(edges);packed.sort()
    for a in range(1,len(packed),2**21):
        b=min(len(packed),a+2**21);assert np.all(packed[a:b]>packed[a-1:b-1])
    count=np.bincount((packed>>32).astype('i4'),minlength=len(terms))
    ptr=np.r_[0,count.cumsum(dtype='i8')]
    docs=packed.astype('i4')
    stats=dict(buyers=len(ro),old_buyers_with_an_additional_snapshot=int(overlap),first_timestamp=int(ro['timestamp'].min()),
               last_timestamp=int(ro['timestamp'].max()),distinct_query_listing_buyer_pairs=len(docs))
    for split,term in split_terms.items():
        base=features.OUT[split]
        dest=WORK/split;dest.mkdir(exist_ok=True)
        ix=np.searchsorted(terms,term)
        yes=np.zeros(len(terms),'?');yes[ix]=1
        active=docs[np.repeat(yes,count)]
        features.atomic(dest/'docs.npy',active);features.atomic(dest/'indptr.npy',np.r_[0,count[ix].cumsum(dtype='i8')])
        for name in ['hist_off','history','query_off','query_item','terms']:
            link=dest/(name+'.npy')
            if not link.exists():link.symlink_to(base/(name+'.npy'))
        raw,c,h,n,nh=features.raw(features.VAL if split=='val' else features.TEST)
        assert ro['timestamp'].max()<raw['timestamp'].min()
        excluded=(raw.join(ro.select('user_id','doc'),on='user_id',how='left',validate='m:1',maintain_order='left')
                  ['doc'].cast(pl.Int32).fill_null(-1).to_numpy())
        features.atomic(dest/'excluded_doc.npy',excluded)
        subprocess.run([str(base/'search-exact'),str(dest),str(len(ro))],check=True)
        bits=np.fromfile(dest/'flags.bin',dtype='u1').reshape(-1,2)
        assert len(bits)==n.sum() and not np.any((bits[:,0]!=bits[:,1])&np.repeat(excluded<0,n))
        val=pl.DataFrame({KEY:np.repeat(raw[KEY].to_numpy(),n),ID:c,'recent':bits[:,0].astype(bool)})
        val.write_parquet(dest/'witness.parquet')
        stats[split]=dict(feeds=len(raw),rows=len(val),own_profiles=int((excluded>=0).sum()),self_excluded_rows=int((bits[:,0]<bits[:,1]).sum()),
                          witnessed=int(bits[:,0].sum()))
    (HERE/'bank.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats,flush=True)
if __name__=='__main__':bank()
