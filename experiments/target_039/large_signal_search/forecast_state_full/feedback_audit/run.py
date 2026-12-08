"""Disentangle observed feedback about a scored listing from other later behavior."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ...organic_choices.data import H
from ...market.graph import embeddings,RAW_TRAIN
from ...prospective_choices.stage import WORK as PROS
from experiments.target_039.retrieval.action_coverage.collect import anchored_prefix
HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-forecast-state-full')


def norm(x):
    x=np.asarray(x,dtype='f8');return x/np.maximum(1e-15,np.linalg.norm(x,axis=-1,keepdims=True))


def main():
    with np.load(WORK/'train.npz') as store:
        load=['feed','next_feed','user','next_user','ts','next_ts','cand_idx','item','slot','held','state_valid','pair_pos','pair_hard']
        d={k:store[k] for k in load}
    rows=np.flatnonzero(d['held']&d['state_valid']&(d['pair_pos']>=0)&(d['pair_hard']>=0))
    u=norm(d['user'][rows]);v=norm(d['next_user'][rows]);dot=(u*v).sum(1).clip(-1,1)
    change=v-dot[:,None]*u;mag=np.linalg.norm(change,axis=1)
    pos=d['pair_pos'][rows];neg=d['pair_hard'][rows];table=embeddings(RAW_TRAIN)
    diff=norm(table[d['cand_idx'][pos]])-norm(table[d['cand_idx'][neg]])
    baseline=(u*diff).sum(1);truth=(norm(change)*diff).sum(1)
    known=mag>=1e-9
    def acc(x):
        return np.where(abs(x)<=1e-12,.5,x>0).astype(float)
    actual=acc(truth);old=acc(baseline)
    assert int(known.sum())==15269
    np.testing.assert_allclose(actual[known].mean(),json.loads((WORK/'held-oracle.json').read_text())['source_held']['pair_hard']['all']['actual_unit_tangent']['accuracy_half_for_tie'],atol=1e-12,rtol=0)
    # Exact same anchor and endpoint IDs, all raw histories are from those two train snapshots.
    e=d['feed'][rows];n=d['next_feed'][rows]
    early=pl.scan_parquet(PROS/'earlier.parquet').select('feed_id','item_id',*H).filter(pl.col('feed_id').is_in(pl.Series(e).implode())).collect()
    late=pl.scan_parquet(PROS/'later.parquet').select('feed_id',*H).filter(pl.col('feed_id').is_in(pl.Series(n).implode())).collect()
    assert len(early)==len(late)==len(rows)
    arows=dict(zip(early['feed_id'].to_list(),early.select('item_id',*H).rows()));brows=dict(zip(late['feed_id'].to_list(),late.select(H).rows()))
    length=np.full(len(rows),-1);pe=np.zeros(len(rows),bool);ne=pe.copy()
    only_outside=np.full(len(rows),np.nan)
    for j,(f,b) in enumerate(zip(e,n)):
        offered,oid,oix,ocat,oty,osrc=arows[f];nid,nix,ncat,nty,nsrc=brows[b]
        before=tuple(zip(oid,oty,osrc));after=tuple(zip(nid,nty,nsrc))
        prefix=anchored_prefix(before,after)
        if prefix is None:continue
        length[j]=len(prefix)
        new_ids={it for it,_,_ in prefix if it>0}
        pe[j]=d['item'][pos[j]] in new_ids; ne[j]=d['item'][neg[j]] in new_ids
        skip=set(oid)|set(offered); idx=[]
        for k in range(len(prefix)-1,-1,-1):
            it,ty,src=prefix[k]
            if it<=0 or it in skip:continue
            skip.add(it)
            if ty==1 and src==1 and nix[k]>=0:idx.append(nix[k])
            if len(idx)==3:break
        if idx:
            mean=norm(table[idx]).mean(axis=0)
            q=mean-(mean@u[j])*u[j];size=np.linalg.norm(q)
            if size>1e-7:only_outside[j]=float(diff[j]@(q/size))
    gap=(d['next_ts'][rows]-d['ts'][rows])/3600.
    slot=np.abs(d['slot'][pos].astype(int)-d['slot'][neg])
    strict=known&(np.abs(baseline)<=.05)&(slot<=12)
    def measures(use):
        ext=use&np.isfinite(only_outside)
        return dict(rows=int(use.sum()),oracle=float(actual[use].mean()) if use.any() else None,old=float(old[use].mean()) if use.any() else None,
                    independent_outside_rows=int(ext.sum()),direction_from_outside_actions=float(acc(only_outside[ext]).mean()) if ext.any() else None)
    reports={}
    for name,sel in [('all_pairs',known),('matched_cosine_position',strict)]:
        reports[name]={'all':measures(sel),'aligned':measures(sel&(length>=0)),'new_prefix_empty':measures(sel&(length==0)),
                       'unaligned':measures(sel&(length<0)),'positive_reappears_negative_absent':measures(sel&pe&~ne),
                       'neither_reappears_nonempty':measures(sel&~pe&~ne&(length>0)),'negative_reappears':measures(sel&ne)}
    bins=np.column_stack([np.digitize(gap,[1,6,24]),np.digitize(length,[4,11,31]),np.digitize(mag,[.1,.25,.5])])
    eligible=strict&~ne&(length>0);mass=[];prior=[];rhs=[]
    for key in np.unique(bins[eligible],axis=0):
        mask=eligible&(bins==key).all(1);a=mask&pe;b=mask&~pe
        if min(a.sum(),b.sum())<3:continue
        mass.append(min(a.sum(),b.sum()));prior.append([old[a].mean(),old[b].mean()]);rhs.append([actual[a].mean(),actual[b].mean()])
    report=dict(conditional=reports,matched_strata=dict(strata=len(mass),total_overlap_weight=int(sum(mass)),
               prior_accuracy_positive_present_absent=np.average(prior,weights=mass,axis=0).tolist(),
               future_accuracy_positive_present_absent=np.average(rhs,weights=mass,axis=0).tolist()))
    (HERE/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(report),flush=True)
if __name__=='__main__':main()
