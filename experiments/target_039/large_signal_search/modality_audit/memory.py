"""Recover old events from earlier train snapshots, keeping labels absent from the process."""
import json
from collections import defaultdict
import numpy as np
import polars as pl
from .stage import HERE, WORK, EV

ARMS = ('archive', 'current', 'foreign')


def table(row):
    return np.column_stack([row[k] for k in EV]).astype('i4', copy=False)


def unique_rows(x):
    if not len(x):
        return x
    good = x[x[:, 0] > 0]
    _, keep = np.unique(good[:, 0], return_index=True)
    return good[np.sort(keep)]


def overlap(current, past):
    # Verify the entire overlapping suffix, ignoring split-specific vector indices.
    for start in np.flatnonzero(current[:-7, 0] == past[0, 0]):
        n = len(current) - start
        if n <= len(past) and np.array_equal(current[start:, :4], past[:n, :4]):
            return n
    return 0


def in_slate(rows, categories):
    return rows[(rows[:, 4] >= 0) & np.isin(rows[:, 1], categories)][:16]


def profiles():
    by_user = defaultdict(list)
    for row in pl.read_parquet(WORK/'past.parquet').iter_rows(named=True):
        by_user[row['user_id']].append((row['timestamp'], table(row)))
    state = {}
    ordering = []
    for uid, snapshots in by_user.items():
        all_events = unique_rows(np.concatenate([s[1] for s in snapshots]))
        state[uid] = all_events
        major = np.bincount(all_events[:, 1], minlength=128).argmax() if len(all_events) else -1
        ordering.append((major, len(all_events)//32, snapshots[0][0], uid))
    uids = [r[-1] for r in sorted(ordering)]
    foreign = dict(zip(uids, uids[1:] + uids[:1]))
    return by_user, state, foreign


def extract(split, by_user, state, foreign):
    raw=pl.read_parquet(WORK/f'{split}.parquet')
    shape=(len(raw),16,4)
    arrays={arm:np.full(shape,-1,'i4') for arm in ARMS}
    audit={k:np.zeros(len(raw),'i4') for k in ('returning','length','old_ids','aligned','verified_old_ids','slots','actual_slots','archive_snapshots')}
    ids=[]; exact=[]; proven=[]
    for j,r in enumerate(raw.iter_rows(named=True)):
        uid=r['user_id'];cand=np.sort(np.asarray(r['item_id'],'i4'));ids.append(cand)
        hit=np.zeros(len(cand),bool); verified=hit.copy()
        exact.append(hit);proven.append(verified)
        audit['length'][j]=len(r[EV[0]])
        if uid<=0 or uid not in state:
            continue
        audit['returning'][j]=1
        if audit['length'][j]!=256:
            continue
        current=table(r); now=unique_rows(current)
        snapshots=by_user[uid]
        assert snapshots[0][0]<r['timestamp']
        unused=state[uid][~np.isin(state[uid][:,0],now[:,0])]
        audit['old_ids'][j]=len(unused)
        audit['archive_snapshots'][j]=len(snapshots)
        if not len(unused):
            continue
        hit[:]=np.isin(cand,unused[:,0])
        proven_parts=[]
        for _, old in snapshots:
            if len(old)<8:
                continue
            n=overlap(current,old)
            if n:
                audit['aligned'][j]=max(audit['aligned'][j],n)
                proven_parts.append(old[n:,0])
        if proven_parts:
            known=np.intersect1d(np.concatenate(proven_parts),unused[:,0])
            audit['verified_old_ids'][j]=len(known)
            verified[:]=np.isin(cand,known)
        cats=np.unique(r['category_id'])
        archive=in_slate(unused,cats)
        other=state[foreign[uid]]
        assert uid!=foreign[uid]
        donor=in_slate(other[~np.isin(other[:,0],now[:,0])],cats)
        late=in_slate(now[32:],cats)
        audit['actual_slots'][j]=len(archive)
        n=min(len(archive),len(donor),len(late))
        audit['slots'][j]=n
        for name,rows in zip(ARMS,[archive,late,donor]):
            arrays[name][j,:n]=rows[:n,1:]
    ns=raw['item_id'].list.len().to_numpy()
    out={**arrays,**audit,'feed':raw['feed_id'].to_numpy(),'item':np.concatenate(ids),'n':ns,
         'exact':np.concatenate(exact),'verified':np.concatenate(proven)}
    np.savez_compressed(WORK/f'memory-{split}.npz',**out)
    return dict(feeds=len(raw),returning=int(audit['returning'].sum()),
                returning_max=int(((audit['returning']>0)&(audit['length']==256)).sum()),
                novel_archive=int((audit['old_ids']>0).sum()),total_restored_distinct_per_feed=int(audit['old_ids'].sum()),
                anchored=int((audit['aligned']>0).sum()),proven_restored_distinct_per_feed=int(audit['verified_old_ids'].sum()),
                usable_own=int((audit['actual_slots']>0).sum()),eligible_matched=int((audit['slots']>0).sum()),
                mean_replaced_when_eligible=float(audit['slots'][audit['slots']>0].mean()),
                exact_candidates=int(out['exact'].sum()),verified_exact_candidates=int(out['verified'].sum()))


def main():
    by_user,state,foreign=profiles()
    coverage={k:extract(k,by_user,state,foreign) for k in ['val','test']}
    (HERE/'coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    print(coverage,flush=True)


if __name__=='__main__':
    main()
