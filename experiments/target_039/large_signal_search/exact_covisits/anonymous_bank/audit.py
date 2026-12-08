"""Raw independent ordered-tuple replay of every candidate in sampled full official feeds."""
from functools import lru_cache

import numpy as np
import polars as pl

from .stage import HERE,WORK,ID,KEY,HIST,VAL,FILES,save
from ..release.features import OUT


def windows(seq,n,needed):
    return {tuple(seq[j:j+n]) for j in range(len(seq)-n+1) if len(set(seq[j:j+n]))>=needed}


def direct():
    c=np.fromfile(WORK/'component.bin','i4');docs=pl.read_parquet(WORK/'donors.parquet')
    assert docs[KEY].n_unique()==len(c) and np.all(c>=np.arange(len(c)))
    q=pl.read_parquet(str(VAL/'*.parquet'),columns=[KEY,HIST,'timestamp']).sort(KEY)
    exposed=pl.read_parquet(OUT['val']/'witness.parquet',columns=[KEY,ID]).group_by(KEY,maintain_order=True).agg(ID)
    np.testing.assert_array_equal(q[KEY],exposed[KEY]);q=q.join(exposed,on=KEY,validate='1:1',maintain_order='left')
    flags=np.fromfile(WORK/'flags.bin','u1').reshape(-1,2,3)
    off=np.fromfile(WORK/'qo.bin','i8');summed=np.add.reduceat(flags,off[:-1],axis=0)
    groups=dict(random=np.arange(len(q)),primary_self_removed=np.flatnonzero(summed[:,0,0]>summed[:,0,1]),
                strict_self_removed=np.flatnonzero(summed[:,0,1]>summed[:,0,2]),personal=np.flatnonzero(summed[:,0,1]>0),
                shadow=np.flatnonzero(summed[:,1,1]>0))
    rng=np.random.default_rng(881765);pick={k:rng.choice(v,min(24,len(v)),replace=False) for k,v in groups.items()}
    chosen=np.unique(np.concatenate(list(pick.values()))); candidates=q[chosen]['item_id'].explode().unique().implode()
    active=np.flatnonzero(c==np.arange(len(c))).astype('u4')
    rows=(docs.with_row_index('row').filter(pl.col('row').is_in(pl.Series(active).implode()))
        .select('row',pl.col('events').list.unique().alias('item')).explode('item').filter(pl.col('item').is_in(candidates))
        .group_by('item').agg('row'))
    posting={k:v for k,v in rows.iter_rows()}; members={}
    for n,r in enumerate(c):members.setdefault(int(r),[]).append(n)
    subs=np.fromfile(WORK/'qc.bin','i4')
    @lru_cache(maxsize=8000)
    def facts(name,num):
        seq=(docs['events'][num].to_list() if name=='d' else q[HIST][num].to_list())
        seq=tuple(x for x in seq if x>0)
        return seq,set(seq),windows(seq,8,4),windows(seq,3,2)
    def contained(a,u,b):
        return len(a)<8 and len(u)>=2 and any(b[i:i+len(a)]==a for i in range(len(b)-len(a)+1))
    def risk(qq,dd):
        a,ui,aa,aaa=facts('q',qq);b,uj,bb,bbb=facts('d',dd)
        if aa&bb or contained(a,ui,b) or contained(b,uj,a):return 2
        return int(min(len(ui),len(uj))<8 or bool(aaa&bbb) or len(ui&uj)>=3)
    scored=0;hitrows=0;checked=set()
    for idx in chosen:
        real=int(idx);want=q[ID][real].to_list();ref=np.zeros((len(want),2,3),'u1')
        for col,hh in enumerate([real,int(subs[real])]):
            if hh<0:continue
            uu=facts('q',hh)[1]
            for z,x in enumerate(want):
                for dd in posting.get(x,[]):
                    if not (facts('d',dd)[1]&uu-{x}):continue
                    ref[z,col,0]=1;checked.update(members[dd])
                    rr=max(risk(u,ex) for u in {real,hh} for ex in members[dd])
                    if rr<2:ref[z,col,1]=1
                    if rr==0:ref[z,col,2]=1;break
        np.testing.assert_array_equal(ref,flags[off[real]:off[real+1]])
        scored+=len(want);hitrows+=int(ref[:,0,1].sum())
    # Compare a seeded sample of source records directly to its actual train-parquet row.
    src=sorted(checked);sample=rng.choice(src,min(128,len(src)),replace=False)
    selected=docs[sample].select(KEY,'timestamp','events')
    raw=(pl.scan_parquet(FILES).select(KEY,'timestamp','user_id',HIST)
         .filter(pl.col(KEY).is_in(selected[KEY].implode())).collect().sort(KEY))
    expected=selected.sort(KEY);np.testing.assert_array_equal(raw[KEY],expected[KEY]);np.testing.assert_array_equal(raw['timestamp'],expected['timestamp'])
    assert raw['user_id'].max()==0 and raw.select(pl.col(HIST).list.eval(pl.element().filter(pl.element()>0))).to_series().to_list()==expected['events'].to_list()
    rep=dict(sampled_complete_feeds=len(chosen),sampled_candidates=scored,compared_flags=6*scored,mismatches=0,
             main_hits=hitrows,checked_donor_source_rows=len(sample),direct_parquet_uid_time_and_history_mismatches=0,
             strata={k:len(v) for k,v in pick.items()},seed=881765)
    save(HERE/'audit.json',rep);print(rep,flush=True)


if __name__=='__main__':direct()
