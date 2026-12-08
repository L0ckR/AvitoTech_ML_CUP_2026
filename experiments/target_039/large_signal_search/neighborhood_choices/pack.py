"""Pack actual organic donor events at their original offsets, plus past query topic membership."""
from pathlib import Path
import json
import numpy as np
import polars as pl
from ..shared_assortment.stage import FILES,VFILES,WORK as SHARED
from ..episode_return.train import Codebook,TRAIN,VAL
from ..exact_covisits.data import WORK as EXACT

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-neighborhood-choices')
H=['history__item_id','history__item_id__embedding_idx','history__category_id','history__event_type','history__event_source']

def main():
    ne=np.fromfile(WORK/'neighbors.bin','i4').reshape(-1,6);assert np.all(ne[::2,1]==0) and np.all(ne[1::2,1]==1) and np.array_equal(ne[::2,4],ne[1::2,4])
    needed=np.unique(ne[:,2]);donor=pl.read_parquet(SHARED/'donors.parquet').sort('doc');df=donor.filter(pl.col('doc').is_in(needed));key=df['feed_id'].to_numpy()
    donor['timestamp'].to_numpy().astype('i4').tofile(WORK/'donor-time.bin')
    lens=np.fromfile(EXACT/'length.bin','i4');n=np.zeros(len(lens),'i4');n[needed]=lens[needed];offset=np.r_[0,n.cumsum()].astype('i8');offset.tofile(WORK/'donor-offset.bin')
    packed=np.memmap(WORK/'donor-events.bin','i4',mode='w+',shape=(offset[-1],3));vec=Codebook(TRAIN);covered=0
    for j,path in enumerate(FILES):
        d=pl.scan_parquet(path).select('feed_id',*H).filter(pl.col('feed_id').is_in(key)).collect().join(df.select('feed_id','doc'),on='feed_id',validate='1:1')
        if not len(d):continue
        flat=d.with_columns(pl.int_ranges(0,pl.col(H[0]).list.len()).alias('age')).explode(*H,'age').filter(pl.col('age').is_not_null())
        pos=offset[flat['doc'].to_numpy()]+flat['age'].to_numpy();nodes=vec.nodes(flat[H[1]],flat[H[2]])
        packed[pos,0]=flat[H[0]].to_numpy();packed[pos,1]=nodes;packed[pos,2]=(flat[H[3]].to_numpy()==1).astype('i4')+2*(flat[H[4]].to_numpy()==1)
        covered+=len(pos)
        if (j+1)%128==0:print(j+1,covered,flush=True)
    assert covered==offset[-1];packed.flush()
    roster=pl.read_parquet(EXACT/'queries.parquet').sort('q');arr=[]
    for wave,paths,source in [('h',FILES,vec),('v',VFILES,Codebook(VAL))]:
        queries=roster.filter(pl.col('wave')==wave);d=pl.scan_parquet(paths).select('feed_id',*H[:3]).filter(pl.col('feed_id').is_in(queries['feed_id'].implode())).collect().join(queries.select('feed_id','q'),on='feed_id',validate='1:1').explode(*H[:3]).filter(pl.col(H[0])>0)
        nodes=source.nodes(d[H[1]],d[H[2]]);arr.append(d.select('q',pl.col(H[0]).alias('item')).with_columns(pl.Series('node',nodes)))
    hist=pl.concat(arr).unique(['q','item'],keep='first').sort('q','item');hist.to_numpy().astype('i4').tofile(WORK/'query-history.bin')
    q=pl.read_parquet(SHARED/'query.parquet',columns=['q','item_id','node']);q.to_numpy().astype('i4').tofile(WORK/'query.bin')
    npaired=np.bincount(ne[::2,0],minlength=len(roster));stats=dict(query_counts={w:dict(queries=int((roster['wave']==w).sum()),at_least_one_matched_pair=int(np.sum(npaired[(roster['wave']==w).to_numpy()]>0)),mean_matched_pairs=float(npaired[(roster['wave']==w).to_numpy()].mean())) for w in ['v','h']},distinct_donors=len(needed),donor_pair_records=len(ne)//2,mean_shared_anchors_multidonor=float(ne[::2,5].mean()),donor_events=int(covered),mean_recent_anchor_age=[float(ne[arm::2,3].mean()) for arm in (0,1)])
    (HERE/'sample.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats,flush=True)

if __name__=='__main__':main()
