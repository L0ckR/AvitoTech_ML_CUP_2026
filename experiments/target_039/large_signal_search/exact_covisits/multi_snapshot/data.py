"""Index only original train buyer histories. Query vocabulary only prunes postings that can never match."""
from pathlib import Path
import json
import numpy as np
import polars as pl
from ..data import HIST,FILES,ID,KEY,SHARED
from ..release import features
from ..recent.data import WORK as RECENT

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-multi-snapshot')
HC='history__category_id'
def main():
    WORK.mkdir(exist_ok=True)
    raw=pl.scan_parquet(FILES).select(KEY,'user_id','timestamp',pl.col(HIST).list.len().alias('nh'),
                                       pl.col(HC).list.first().fill_null(-1).alias('last_cat')).collect()
    banks={k:pl.read_parquet(path/'donors.parquet',columns=[KEY,'user_id']) for k,path in [('old',SHARED),('recent',RECENT)]}
    all_users=pl.concat(list(banks.values()))['user_id'].unique();eligible=raw.filter(pl.col('user_id').is_in(all_users.implode()))
    sizes=eligible.group_by('user_id').len().rename({'len':'snapshots'})
    ro=(eligible.join(sizes.filter(pl.col('snapshots')>=2),on='user_id',validate='m:1')
            .with_columns(*(pl.col(KEY).is_in(d[KEY].implode()).alias(k) for k,d in banks.items()))
            .sort('user_id','timestamp',KEY).with_columns((pl.col(KEY).cum_count().over('user_id')-1).alias('ord')).sort(KEY))
    fid=ro[KEY].to_numpy();uids,person=np.unique(ro['user_id'].to_numpy(),return_inverse=True)
    extra=~(ro['old'].to_numpy()|ro['recent'].to_numpy());order=ro['ord'].to_numpy()
    assert np.all(uids>0) and not np.intersect1d(banks['old'][KEY],banks['recent'][KEY]).size
    # A pseudo-buyer keeps its first snapshot. Reassign the later ones within stratum at the same ordinal.
    n=ro['snapshots'].to_numpy().astype('i8');nh=ro['nh'].to_numpy();t=ro['timestamp'].to_numpy()
    key=np.column_stack((n,order,np.digitize(nh,[16,48,96,160,230]),ro['last_cat'].to_numpy(),(t-t.min())//172800))
    _,cell=np.unique(key,axis=0,return_inverse=True);rng=np.random.default_rng(971285)
    ids=np.flatnonzero(order>0);ix=ids[np.lexsort((rng.random(len(ids)),cell[ids]))];starts=np.r_[0,np.flatnonzero(np.diff(cell[ix]))+1]
    count=np.diff(np.r_[starts,len(ix)]);rot=np.repeat(starts,count)+(np.arange(len(ix))-np.repeat(starts,count)+1)%np.repeat(count,count)
    fake=person.copy();fake[ix]=person[ix[rot]];assert np.all((fake[ix]!=person[ix])==(np.repeat(count,count)>1))
    terms=np.load(RECENT/'terms.npy');lookup=np.full(int(terms[-1])+1,-1,'i4');lookup[terms]=np.arange(len(terms),dtype='i4')
    sample=np.sort(rng.choice(len(uids),size=10000,replace=False));sample_rows=np.isin(person,sample)
    sample_h={};chunks=[];n_events=0
    for j,path in enumerate(FILES):
        rows=pl.read_parquet(path,columns=[KEY,HIST]);f=rows[KEY].to_numpy();d=np.searchsorted(fid,f);use=(d<len(fid))&(fid[d.clip(max=len(fid)-1)]==f)
        r=rows.with_columns(pl.Series('doc',d.astype('i4'))).filter(pl.Series(use));dd=r['doc'].to_numpy()
        keep_sample=r.filter(pl.Series(sample_rows[dd]))
        for row in keep_sample.select('doc',HIST).iter_rows():sample_h[row[0]]=set(h for h in row[1] if h>0)
        rr=r.select('doc',HIST).explode(HIST).filter((pl.col(HIST)>0)&(pl.col(HIST)<len(lookup)))
        it=lookup[rr[HIST].to_numpy()];doc=rr['doc'].to_numpy();keep=it>=0
        chunks.append(np.unique((it[keep].astype('u8')<<32)|doc[keep].astype('u8')))
        n_events+=r[HIST].list.len().sum()
        if (j+1)%128==0:print('scanned',j+1,flush=True)
    indices=np.concatenate(chunks);del chunks,lookup;indices.sort()
    ids=(indices>>32).astype('i4');length=np.bincount(ids,minlength=len(terms));indptr=np.r_[0,length.cumsum(dtype='i8')]
    docs=indices.astype('i4');assert np.all(np.diff(indices)>0);del indices,ids
    np.save(WORK/'indptr.npy',indptr);np.save(WORK/'docs.npy',docs);np.save(WORK/'terms.npy',terms)
    np.save(WORK/'people.npy',uids.astype('i4'));np.save(WORK/'person.npy',person.astype('i4'));np.save(WORK/'fake.npy',fake.astype('i4'));np.save(WORK/'added.npy',extra.astype('i4'))
    ro.write_parquet(WORK/'roster.parquet')
    # Unfiltered ID sets of a random sample of repeat buyers, independent of query vocabulary.
    byuser={}
    for row,h in sample_h.items():byuser.setdefault(int(person[row]),[]).append((int(order[row]),h))
    summary=[]
    for history in byuser.values():
        history.sort();sets=[h for _,h in history];f=sets[0];l=sets[-1];union=set.union(*sets)
        summary.append([len(sets),len(f),len(l),len(f&l),len(l-f),len(f-l),len(union),int(f==l),int(bool(f-l) and bool(l-f))])
    ss=np.asarray(summary)
    stats=dict(raw_snapshots=len(raw),known_uid_snapshots=raw.filter(pl.col('user_id')>0).height,
            observed_bank_people=len(all_users),eligible_snapshots=len(eligible),repeated_people=len(uids),repeated_snapshots=len(ro),added_snapshots=int(extra.sum()),
            witnessed_old_and_recent_people=len(np.intersect1d(banks['old']['user_id'],banks['recent']['user_id'])),eligible_min_time=int(t.min()),eligible_max_time=int(t.max()),
            positive_uid_snapshots_outside_banks=int(raw.filter((pl.col('user_id')>0)&~pl.col('user_id').is_in(all_users.implode())).height),
            all_source_history_events=int(n_events),retained_item_snapshot_postings=len(docs),matched_control_reassigned=int(np.sum(fake!=person)),
            control_noninitial_snapshots=int((order>0).sum()),identical_timestamp_snapshot_pairs=int(ro.select(pl.struct('user_id','timestamp').is_duplicated().sum()).item()),
            unfiltered_sample=dict(buyers=len(ss),mean_snapshots=float(ss[:,0].mean()),first_size=float(ss[:,1].mean()),last_size=float(ss[:,2].mean()),
            intersection=float(ss[:,3].mean()),last_only=float(ss[:,4].mean()),first_only=float(ss[:,5].mean()),union_all=float(ss[:,6].mean()),
            same_first_last=int(ss[:,7].sum()),both_complementary=int(ss[:,8].sum())))
    (HERE/'inventory.json').write_text(json.dumps(stats,indent=2)+'\n');print(stats,flush=True)

if __name__=='__main__':main()
