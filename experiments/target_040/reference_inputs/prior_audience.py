"""Five leave-buyer-out item history counts as of the beginning of each train day."""
import fcntl
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data import flatten

from neural_prepare import write_json
from ..full_graph.pool import digest
from . import event_counts


OUT = Path(".cache/target040/reference-inputs/prior-audience")
NAMES = ("prior_hist_all", "prior_hist_type1", "prior_hist_type2", "prior_hist_type3", "prior_hist_type4")
CAP = 65535


@nb.njit(cache=True)
def change(state, h_off, h_size, item, kind, f, sign):
    for k in range(h_off[f], h_off[f]+h_size[f]):
        i, t = item[k], kind[k]
        state[i, 0] += sign
        if 1 <= t <= 4:
            state[i, t] += sign


@nb.njit(cache=True)
def query_day(out, state, prior, owners, co, size, candidate, ho, hlen, event, kind, start, stop):
    changes = 0
    for f in range(start, stop):
        previous = prior[owners[f]]
        # Anonymous snapshots have no shared owner. prior[0] always stays -1.
        if previous >= 0:
            change(state, ho, hlen, event, kind, previous, -1)
            changes += 1
        for r in range(co[f], co[f]+size[f]):
            for k in range(5):
                amount = state[candidate[r], k]
                if amount < 0:
                    raise ValueError("Negative count after buyer exclusion")
                out[r, k] = min(amount, CAP)
        if previous >= 0:
            change(state, ho, hlen, event, kind, previous, 1)
    return changes


@nb.njit(cache=True)
def close_day(state, prior, banned, owners, ho, hlen, event, kind, start, stop):
    for f in range(start, stop):
        owner = owners[f]
        if banned[owner]:
            continue
        if owner != 0:
            old = prior[owner]
            if old >= 0:
                change(state, ho, hlen, event, kind, old, -1)
            prior[owner] = f
        change(state, ho, hlen, event, kind, f, 1)


def check_toy():
    owners = np.array([1, 1, 2, 0, 3, 1, 0, 2])
    history = [[7,7], [7,8], [7,9], [7], [7], [9], [], [8,8]]
    events = [[2,1], [1,3], [2,4], [1], [1], [2], [], [3,3]]
    hlen = np.array(list(map(len, history)))
    ho = np.r_[0, hlen.cumsum()[:-1]]
    item, kind = np.array(sum(history, [])), np.array(sum(events, []))
    size = np.full(len(owners), 3)
    co = np.arange(len(owners))*3
    candidate = np.tile([7,8,9], len(owners))
    banned = np.array([False,False,False,True])
    state = np.zeros((10,5), "i4")
    prior = np.full(4,-1,"i4")
    out = np.zeros((len(candidate),5),"u2")
    for start,stop in [(0,5),(5,7),(7,8)]:
        query_day(out,state,prior,owners,co,size,candidate,ho,hlen,item,kind,start,stop)
        for f in range(start,stop):
            selected = [j for j in range(start) if not banned[owners[j]] and
                        (owners[j] == 0 or (owners[j] != owners[f] and owners[j] not in owners[j+1:start]))]
            direct = np.zeros((3,5),"i4")
            for j in selected:
                for i,t in zip(history[j],events[j],strict=True):
                    direct[i-7,0] += 1
                    direct[i-7,t] += 1
            np.testing.assert_array_equal(out[co[f]:co[f]+3],direct)
        close_day(state,prior,banned,owners,ho,hlen,item,kind,start,stop)
    assert prior[0] == -1 and prior[3] == -1


def run():
    check_toy()
    feeds = {s:flatten.read_feeds(s) for s in ("train","val","test")}
    train = feeds["train"]
    times, owners = (train[k].to_numpy() for k in ("timestamp","user_id"))
    if np.any(np.diff(times.astype("i8")) < 0):
        raise ValueError("Nonchronological source snapshots")
    days = flatten.moscow_day(times)
    excluded = np.unique(np.concatenate([feeds[s]["user_id"].to_numpy() for s in ("val","test")]))
    banned = np.zeros(1+max(int(owners.max()),int(excluded.max())),bool)
    banned[excluded[excluded>0]] = True
    co,size,ho,hlen = flatten.feed_layout(train)
    item,kind = (flatten.read_flat("train",n) for n in ("hist_item_id","hist_event_type"))
    candidates = {s:flatten.read_flat(s,"cand_item_id") for s in feeds}
    state = np.zeros((1+max(int(item.max()),*[int(x.max()) for x in candidates.values()]),5),"i4")
    if (min(int(item.min()),*[int(x.min()) for x in candidates.values()]) < 0
            or kind.min() < 1 or kind.max() > 10 or times[-1] >= min(feeds[s]["timestamp"].min() for s in ("val","test"))):
        raise ValueError("Invalid source or evaluation timestamps")
    prior = np.full(len(banned),-1,"i4")
    boundaries = np.r_[0,np.flatnonzero(np.diff(days))+1,len(days)]
    tmp = OUT/"train.partial"
    values = np.lib.format.open_memmap(tmp, mode="w+", dtype="u2", shape=(len(candidates["train"]),5))
    records = []
    for start,stop in zip(boundaries[:-1],boundaries[1:],strict=True):
        subtracted = query_day(values,state,prior,owners,co,size,candidates["train"],ho,hlen,item,kind,start,stop)
        close_day(state,prior,banned,owners,ho,hlen,item,kind,start,stop)
        records.append(dict(day=int(days[start]),feeds=int(stop-start),own_snapshots_removed=int(subtracted)))
        print("day",records[-1], flush=True)
    values.flush()
    del values
    tmp.replace(OUT/"train.npy")
    # An independent, one-pass final index counts every event type for the queried IDs.
    table = pl.read_parquet(event_counts.OUT/"items.parquet").sort("item_id")
    keys = table["item_id"].to_numpy()
    expected = table.select(event_counts.COLUMNS[:5]).to_numpy()
    np.testing.assert_array_equal(state[keys],expected)
    for s in ("val","test"):
        arr = candidates[s]
        path = OUT/(s+".npy")
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as handle:
            np.save(handle,np.minimum(state[arr],CAP).astype("u2"),allow_pickle=False)
        tmp.replace(path)
    record = dict(source="Latest earlier-day train snapshot per other known buyer and all earlier anonymous snapshots",
                  excluded_users=int(banned.sum()), columns=list(NAMES), cap=CAP, days=records,
                  rows={s:len(x) for s,x in candidates.items()}, independent_final_items=len(keys),
                  counts_checked=len(keys)*5, toy_own_exclusion=True, source_control_sha=digest(event_counts.OUT/"items.parquet"),
                  files={s:digest(OUT/(s+".npy")) for s in feeds})
    write_json(OUT/"receipt.json",record)
    write_json(Path(__file__).with_name("prior-audience.json"),record)
    print("verified",record["counts_checked"],record["rows"], flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
