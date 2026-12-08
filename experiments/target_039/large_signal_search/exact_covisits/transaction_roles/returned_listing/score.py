"""Transfer returned-listing outcomes through another shared exact prior listing."""
from collections import defaultdict
import numpy as np
import polars as pl
from .stage import WORK,ar,load,save,inventory

SEED=642903
OLD=1789603200


def records():
    archive=np.load(WORK/'roster.npz');g2uid=archive['uid'];times=archive['time'];feeds=archive['feed']
    rows=ar(WORK,'all-returns')
    g,item,cat,pos,deep,last,y,flag=rows.T
    valid=(y>0)|((y==0)&(pos<deep));rr=np.flatnonzero(valid)
    # One earliest qualified dated outcome for each (A,known buyer). If the first
    # rounded timestamp contains inconsistent labels, drop this vote altogether.
    rr=rr[np.lexsort((feeds[g[rr]],times[g[rr]],g2uid[g[rr]],item[rr]))]
    groups=np.split(rr,1+np.flatnonzero((np.diff(item[rr])!=0)|(np.diff(g2uid[g[rr]])!=0))) if len(rr) else []
    keep=[];conflict=0
    for q in groups:
        same=q[times[g[q]]==times[g[q[0]]]]
        if len(np.unique(y[same]))>1:conflict+=1;continue
        keep.append(int(q[0]))
    selected=rows[keep];hp=ar(WORK,'history-ptr');hh=np.memmap(WORK/'history.bin','i4','r')
    starts=archive['start'];until=archive['until'];order=archive['order'];anchors=[];support=[];all_anchors=[]
    for q in selected:
        group,it=q[:2];contributors=[];other=set();broad=set()
        for gg in np.r_[group,order[starts[group]:until[group]]]:
            assert g2uid[gg]==g2uid[group] and (gg==group or times[gg]<times[group])
            h=hh[hp[gg]:hp[gg+1]]
            broad.update(h.tolist());p=np.searchsorted(h,it)
            if p<len(h) and h[p]==it:
                contributors.append(int(gg));other.update(h.tolist())
        assert contributors
        other.discard(int(it));other.discard(0);anchors.append(other);support.append(contributors)
        broad.discard(int(it));broad.discard(0);all_anchors.append(broad)
    selg=selected[:,0];max_degree=max([len(h) for h in anchors],default=0)
    active=np.array([q.size>0 for q in map(np.asarray,support)],dtype=bool)
    assert active.all()
    pref=dict(valid_rows=len(rr),unique_qualified_votes=len(selected),duplicate_uid_item_rows=len(rr)-len(selected),
              ambiguous_first_timestamp_groups=conflict,positive_votes=int(selected[:,6].sum()),
              unique_voted_items=len(np.unique(selected[:,1])),votes_with_additional_anchor=sum(bool(h) for h in anchors),
              maximum_distinct_additional_anchors=max_degree)
    return selected,anchors,all_anchors,times[selg],pref


def bank(rows,anchors,times,cut):
    keep=np.flatnonzero(times<cut);chosen=rows[keep];hs=[anchors[j] for j in keep];y=chosen[:,6].astype('f8')
    it=chosen[:,1]
    groups=defaultdict(list)
    for r,i in enumerate(it):groups[int(i)].append(r)
    base=float(y.mean()) if len(y) else .5;sham=y.copy();glob=y.copy();rng=np.random.default_rng(SEED)
    mixed=0;possible=0
    for i,idx in groups.items():
        idx=np.array(idx);sham[idx]=rng.permutation(y[idx])
        if len(np.unique(y[idx]))>1:mixed+=1;possible+=len(idx)
    # Auxiliary matched placebo across IDs, preserves outcome multiplicity within
    # category and item degree bin, but does not fix individual item outcome totals.
    degree=np.array([len(groups[int(i)]) for i in it]);cells=defaultdict(list)
    for r,q in enumerate(chosen):cells[(int(q[2]),int(np.log2(degree[r])),bool(q[3]==0),bool(q[3]==q[5]))].append(r)
    for idx in cells.values():glob[idx]=rng.permutation(y[idx])
    b=dict(groups=groups,h=hs,y=y,sham=sham,glob=glob,rate=base)
    info=dict(cut_exclusive=int(cut),votes=len(y),positive_votes=int(y.sum()),source_items=len(groups),
        source_items_with_both_outcomes=mixed,votes_with_within_item_permutation_support=possible,
        within_item_changed=int((sham!=y).sum()),across_item_changed=int((glob!=y).sum()))
    return b,info


def histories_for_queries(split,group_keys):
    needed=pl.Series('feed_id',np.unique(group_keys).astype('i4'))
    if not len(needed):return {}
    cols=['feed_id','history__item_id']
    z=(pl.scan_parquet(list(inventory(split).values())).select(cols).filter(pl.col('feed_id').is_in(needed.implode())).collect())
    assert len(z)==len(needed)
    return {int(f):set(int(v) for v in h if v>0) for f,h in z.iter_rows()}


def lookup(split,banks):
    z=load(split);items=z['item'];feeds=z['feed'];active=np.unique(np.fromiter(banks['full']['groups'],dtype='i4'))
    rows=np.flatnonzero(np.isin(items,active));hist=histories_for_queries(split,feeds[rows]);stats={}
    for name,b in banks.items():
        # count, donor wins, own matching count/wins, within-A sham matched wins,
        # across-A sham total wins & matched wins.
        v=np.zeros((len(rows),7),'i4');witnesses=[]
        for i,r in enumerate(rows):
            it=int(items[r]);ii=b['groups'].get(it,[])
            if not len(ii):continue
            group=int(feeds[r]);h=hist[group]
            a=np.array(ii,dtype='i4')
            match=[j for j in ii if not b['h'][j].isdisjoint(h)]
            j=np.array(match,dtype='i4')
            v[i]=[len(a),b['y'][a].sum(),len(j),b['y'][j].sum(),b['sham'][j].sum(),b['glob'][a].sum(),b['glob'][j].sum()]
            if len(j) and len(witnesses)<30:
                u=int(j[0]);other=next(iter(b['h'][u]&h));assert other!=it
                witnesses.append(dict(feed=group,item=it,anchor=int(other),selected_or_skipped=int(b['y'][u])))
        np.savez(WORK/(split+'-'+name+'.npz'),rows=rows,values=v)
        stats[name]=dict(total_rows=len(items),marginal_item_rows=int((v[:,0]>0).sum()),anchored_rows=int((v[:,2]>0).sum()),
             anchored_rows_with_win=int((v[:,3]>0).sum()),anchored_rows_with_skip=int((v[:,2]>v[:,3]).sum()),
             donor_sham_changes_anchored_result_rows=int((v[:,3]!=v[:,4]).sum()),
             any_within_ID_permutation_can_change=int((np.minimum(v[:,2],v[:,1])>np.maximum(0,v[:,2]-(v[:,0]-v[:,1]))).sum()),samples=witnesses)
    return stats


def main():
    src,anchors,broad,times,overview=records();banks={};info={}
    for name,cut in [('full',min(int(load(k)['time'].min()) for k in ('val','test'))),('lagged',OLD)]:
        banks[name],info[name]=bank(src,anchors,times,cut)
    banks['prior_union'],info['prior_union']=bank(src,broad,times,min(int(load(k)['time'].min()) for k in ('val','test')))
    stats={s:lookup(s,banks) for s in ('val','test')};save('coverage.json',dict(source=overview,banks=info,queries=stats))
    print(overview,info,flush=True)
    print({s:{k:(v['marginal_item_rows'],v['anchored_rows']) for k,v in q.items()} for s,q in stats.items()},flush=True)


if __name__=='__main__':main()
