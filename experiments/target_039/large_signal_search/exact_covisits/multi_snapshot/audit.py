"""Independent raw replay of exact distinct-ID evidence across the donor's complete train windows."""
import json
import sys
import numpy as np
import polars as pl
from .data import WORK,HERE,FILES,HIST,features
def main(split):
    dest=WORK/split;raw=pl.read_parquet(dest/'features.parquet')
    proof=np.fromfile(dest/'proof.bin','i4').reshape(-1,4);terms=np.load(WORK/'terms.npy')
    donors=pl.read_parquet(WORK/'roster.parquet').with_row_index('doc')
    u=donors['user_id'].to_numpy();t=donors['timestamp'].to_numpy()
    f=raw['feed_id'].to_numpy();c=raw['item_id'].to_numpy();x=raw['direct_new'].to_numpy();z=raw['cross_only'].to_numpy();rng=np.random.default_rng(184247)
    cross=np.flatnonzero(z);direct=np.flatnonzero(x)
    cross=cross[rng.choice(len(cross),min(140,len(cross)),replace=False)];direct=direct[rng.choice(len(direct),min(100,len(direct)),replace=False)]
    needed=np.unique(np.r_[u[proof[cross,1]],u[proof[direct,0]]])
    rr=pl.scan_parquet(FILES).filter(pl.col('user_id').is_in(pl.Series(needed).implode())).select('user_id','feed_id','timestamp',HIST).collect()
    idx={int(row['feed_id']):set(i for i in row[HIST] if i>0) for row in rr.iter_rows(named=True)}
    hh={int(k[0]):v['feed_id'].to_list() for k,v in rr.partition_by('user_id',as_dict=True).items()}
    ids=pl.Series(np.unique(np.r_[f[cross],f[direct]]));root=features.VAL if split=='val' else features.TEST
    roster=pl.scan_parquet(str(root/'*.parquet')).filter(pl.col('feed_id').is_in(ids.implode())).select('feed_id','user_id',HIST,'timestamp').collect()
    q={r['feed_id']:(r['user_id'],set(i for i in r[HIST] if i>0),r['timestamp']) for r in roster.iter_rows(named=True)}
    did=donors['feed_id'].to_numpy();oo=donors['old'].to_numpy();rrr=donors['recent'].to_numpy();separate_last_first=0
    for j in cross:
        ac,cd,k=proof[j,1:4];aid=terms[k];cid=c[j];me,h,time=q[f[j]];who=u[cd];s0=idx[did[ac]];s1=idx[did[cd]]
        assert who==u[ac] and who!=me and t[ac]!=t[cd] and min(t[ac],t[cd])<max(t[ac],t[cd])<time
        assert aid!=cid and aid in h and aid in s0 and cid not in s0 and cid in s1 and aid not in s1
        allsets=[idx[feed] for feed in hh[int(who)]]
        assert not any(cid in a and bool(a.intersection(h-{cid})) for a in allsets)
        ix=donors.filter(pl.col('user_id')==who).sort('timestamp','feed_id')['doc'].to_numpy()
        first=idx[did[ix[0]]];last=idx[did[ix[-1]]]
        separate_last_first+=int((aid in first-last and cid in last-first) or (cid in first-last and aid in last-first))
    for j in direct:
        d=proof[j,0];me,h,time=q[f[j]];items=idx[did[d]]
        assert u[d]!=me and t[d]<time and not oo[d] and not rrr[d] and c[j] in items and bool((h-{c[j]})&items)
    ac,cd=proof[z,1],proof[z,2];order=donors['ord'].to_numpy();n=donors['snapshots'].to_numpy()
    assert np.all(t[ac]!=t[cd]);type_=np.where(oo,0,np.where(rrr,1,2))
    stats=dict(split=split,direct_raw_verified=len(direct),cross_raw_verified=len(cross),all_raw_snapshots_of_sampled_donors=len(idx),
               sample_sides_only_first_or_last=int(separate_last_first),cross_all=len(ac),strictly_distinct_timestamps=True,
               first_and_last_chosen_evidence=int(np.sum(((order[ac]==0)&(order[cd]==n[cd]-1))|((order[cd]==0)&(order[ac]==n[ac]-1)))),
               median_days_between_sides=float(np.median(np.abs(t[ac]-t[cd]))/86400),evidence_old_recent_additional_tally=np.bincount(3*type_[ac]+type_[cd],minlength=9).reshape(3,3).tolist())
    (HERE/(split+'-audit.json')).write_text(json.dumps(stats,indent=2)+'\n');print(stats,flush=True)
if __name__=='__main__':main(sys.argv[1])
