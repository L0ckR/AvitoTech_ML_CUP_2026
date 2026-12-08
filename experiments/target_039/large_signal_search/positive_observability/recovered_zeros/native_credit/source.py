"""Stage complete original menus for a native conditional readout."""
import json
import os
from pathlib import Path

import numpy as np
import polars as pl

from features import candidate_features
from ....bracketed_choices import native
from ....input_information.sequence_negatives.assess import hash64
from ....market.graph import embeddings, RAW_TRAIN
from ....sequential_transducer.stage import inventory
from ...data.stage import WORK as LABELS, load_shard
from ..census import COLUMNS

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-native-credit')


def write(name, value):
    (HERE/(name+'.json')).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def roster():
    a = np.load(LABELS/'recovered-zeros'/'occurrences.npy',mmap_mode='r')
    frame = pl.DataFrame({k:a[:,j] for j,k in enumerate(COLUMNS)}).with_row_index('index')
    rows = frame.filter(pl.col('split')>0).select('feed','cat','index','target')
    pair = rows.filter(pl.col('target')==1).join(rows.filter(pl.col('target')==0),on=['feed','cat'])
    pos = a[pair['index'].to_numpy()]
    neg = a[pair['index_right'].to_numpy()]
    take = pos[:,12] > neg[:,12]
    pos,neg = pos[take],neg[take]
    distance = np.abs(pos[:,8]-neg[:,8])
    h = hash64(pos[:,5].astype('u8')*np.uint64(2**32)+neg[:,5].astype('u8'))
    order = np.lexsort((h,distance,pos[:,4]))
    order = order[np.r_[True,np.diff(pos[order,4])!=0]]
    order = order[np.lexsort((hash64(pos[order,4].astype('u8')+391),pos[order,3]))]
    order = order[np.r_[True,np.diff(pos[order,3])!=0]]
    pos,neg = pos[order],neg[order]
    assert (pos[:,0:2] == neg[:,0:2]).all() and not np.any(pos[:,3]<=0)
    r = np.load(LABELS/'roster.npz')
    starts,look,succ = [r[k] for k in ('starts','look','succ')]
    lengths = np.load(LABELS/'history-length.npy',mmap_mode='r')
    hist = np.load(LABELS/'history-tokens.npy',mmap_mode='r')
    records = []
    for shard in np.unique(pos[:,0]):
        off,ids,cat,slot,y = load_shard(int(shard),('offset','iid','cat','pos','target'))
        for k in np.flatnonzero(pos[:,0] == shard):
            p,n = pos[k],neg[k]
            d = p[1]
            w = slice(off[d],off[d+1])
            doc = starts[shard]+d
            old,new = look[doc],look[succ[doc]]
            ii = ids[w]
            assert old>=0 and new>=0 and ii[p[2]]==p[5] and ii[n[2]]==n[5]
            assert y[w][p[2]]==1 and y[w][n[2]]==0
            valid = (y[w]==0) & (cat[w]==p[6]) & (np.abs(slot[w].astype('i4')-n[8])<=10)
            blocked = np.r_[hist[old,:lengths[old]],hist[new,:lengths[new]]].astype('u4')
            unique,counts = np.unique(ii,return_counts=True)
            choices = np.flatnonzero(valid & np.isin(ii,unique[counts==1]) & ~np.isin(ii,blocked))
            if len(choices):
                records.append(dict(feed_id=int(p[4]),uid=int(p[3]),part=int(shard),split=int(p[16]),
                    distance=int(abs(p[8]-n[8])),same_event=bool((p[13:15]==n[13:15]).all()),gap=int(p[11]),
                    strict=bool(p[15]),a_slot=int(p[2]),b_slot=int(n[2]),a_item=int(p[5]),b_item=int(n[5]),
                    pos_a=int(p[8]),pos_b=int(n[8]),control_slots=choices.tolist(),size=len(ii)))
    result = pl.DataFrame(records).sort('feed_id')
    assert result['uid'].n_unique() == len(result) and result['feed_id'].n_unique()==len(result)
    result.write_parquet(WORK/'roster.parquet')
    write('source',dict(candidate_buyers=len(order),eligible_buyers=len(result),full_candidate_rows=int(result['size'].sum()),
                        fit=int((result['split']==1).sum()),hold=int((result['split']==2).sum())))
    return result


def main():
    WORK.mkdir(exist_ok=True)
    frame = roster()
    paths = inventory('train')
    vec = embeddings(RAW_TRAIN)
    for block,(shards,_) in enumerate(native.groups()):
        selected = frame.filter(pl.col('part').is_in(shards))['feed_id']
        rawfile = WORK/f'raw-{block}.parquet'
        numeric = WORK/f'features-{block}.parquet'
        raw = (pl.scan_parquet([paths[s] for s in shards]).select(native.RAW_FIELDS)
               .filter(pl.col('feed_id').is_in(selected.implode())).collect())
        assert len(raw)==len(selected)
        raw.write_parquet(rawfile,compression='lz4')
        data = candidate_features(rawfile,vec)
        tmp = numeric.with_suffix('.partial')
        data.write_parquet(tmp,compression='lz4')
        os.replace(tmp,numeric)
        if block%12==0: print('staged',block,len(frame),flush=True)

if __name__=='__main__':
    main()
