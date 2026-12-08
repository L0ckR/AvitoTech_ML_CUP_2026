"""Collect actual unknown-ID train histories; no target or raw user-vector fields are read."""
from pathlib import Path
import json
import numpy as np
import polars as pl

from ..data import FILES, KEY, ID, HIST
from ..release.features import VAL,OUT
from ..bridge.data import metadata, substitute
from ...shared_assortment.stage import DONOR_END

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-exact-anonymous-bank')


def save(where,what):
    temp=where.with_suffix('.partial.json');temp.write_text(json.dumps(what,indent=2,allow_nan=False)+'\n');temp.replace(where)


def main():
    WORK.mkdir(exist_ok=True)
    files=sorted(FILES);assert len(files)==512
    stores=[];nrows=0;unknown={}
    for j,path in enumerate(files):
        chunk=pl.read_parquet(path,columns=[KEY,'timestamp','user_id',HIST]);nrows+=len(chunk)
        a=chunk.filter(pl.col('user_id').fill_null(0)<=0)
        for v,count in a.group_by('user_id').len().iter_rows():unknown[str(v)]=unknown.get(str(v),0)+count
        stores.append(a.select(KEY,'timestamp',HIST))
    df=pl.concat(stores).sort('timestamp',KEY)
    ln=pl.col(HIST).list.eval(pl.element().filter(pl.element()>0)).alias('events')
    df=df.with_columns(ln).drop(HIST).with_columns(pl.col('events').list.len().alias('len'),pl.col('events').list.n_unique().alias('unique_items'))
    core=(pl.col('unique_items')>=2)
    def profile(x):return dict(snapshots=len(x),empty=int((x['len']==0).sum()),nonempty=int((x['len']>0).sum()),at_least_two_distinct=int((x['unique_items']>=2).sum()),events=int(x['len'].sum()),max_len=x['len'].max())
    keep=df.filter(core)
    # Dedup by newest 32 consecutive raw item IDs, or the entire ordered sequence if shorter.
    dedup=keep.with_columns(pl.col('events').list.head(32).alias('prefix')).unique('prefix',keep='last',maintain_order=True).sort('timestamp',KEY).drop('prefix')
    assert dedup[KEY].n_unique()==len(dedup)
    dedup.write_parquet(WORK/'donors.parquet')
    val=pl.read_parquet(str(VAL/'*.parquet'),columns=[KEY,'timestamp','user_id',HIST]).sort(KEY)
    qkeys=pl.read_parquet(OUT['val']/'witness.parquet',columns=[KEY,ID])
    qs=qkeys.group_by(KEY,maintain_order=True).agg(pl.col(ID));assert qs[KEY].equals(val[KEY])
    assert dedup['timestamp'].max()<val['timestamp'].min()
    meta=metadata(str(VAL/'*.parquet')).sort(KEY);assert meta[KEY].equals(val[KEY]);sham,shamp=substitute(meta)
    items=qs[ID].explode().to_numpy().astype('i4'); qoff=np.r_[0,qs[ID].list.len().to_numpy().cumsum(dtype='i8')]
    for key,z in [('qi',items),('qo',qoff),('qc',sham.astype('i4')),('donor-time',dedup['timestamp'].to_numpy().astype('i4')),('query-time',val['timestamp'].to_numpy().astype('i4'))]:
        z.tofile(WORK/(key+'.bin'))
    def write_rows(frame,col,base):
        length=frame[col].list.len().to_numpy();off=np.r_[0,length.cumsum(dtype='i8')];flat=frame[col].explode().drop_nulls().to_numpy().astype('i4');assert len(flat)==off[-1]
        flat.tofile(WORK/(base+'.bin'));off.tofile(WORK/(base+'-off.bin'))
    write_rows(dedup,'events','dh');write_rows(val,HIST,'qh')
    receipt=dict(shards=len(files),all_train_rows=nrows,unknown_uid_counts=unknown,all=profile(df),old=profile(df.filter(pl.col('timestamp')<DONOR_END)),
                 recent=profile(df.filter(pl.col('timestamp')>=DONOR_END)),two_item_before_dedup=len(keep),donors_after_ordered_prefix32_dedup=len(dedup),
                 short_less_than_eight=int((dedup['len']<8).sum()),source_max_time=int(dedup['timestamp'].max()),min_query_time=int(val['timestamp'].min()),
                 queries=len(val),control=shamp)
    save(HERE/'index.json',receipt);print(receipt,flush=True)


if __name__=='__main__':main()
