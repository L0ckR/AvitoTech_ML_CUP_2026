"""Count ten types of strictly pre-validation events in other buyers' latest train histories."""
import fcntl
import hashlib
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data import flatten
from avito_ranker.features import covisitation

from neural_prepare import write_json
from ..full_graph.pool import digest


OUT = Path(".cache/target040/reference-inputs/event-counts")
COLUMNS = ["historical_events", *[f"historical_type_{kind}" for kind in range(1, 11)]]


@nb.njit(cache=True)
def accumulate(ids, starts, lengths, items, types, lookup, counts):
    total = 0
    for i in ids:
        for j in range(starts[i], starts[i] + lengths[i]):
            item = items[j]
            kind = types[j]
            if kind < 1 or kind > 10 or item < 0:
                raise ValueError("Invalid source event encoding")
            if item < len(lookup):
                row = lookup[item]
                if row >= 0:
                    counts[row, kind-1] += 1
                    total += 1
    return total


def build():
    output = OUT/"items.parquet"
    splits = [flatten.read_feeds(s) for s in ("val", "test")]
    excluded = np.unique(np.concatenate([s["user_id"].to_numpy() for s in splits]))
    excluded = excluded[excluded > 0]
    train = flatten.read_feeds("train")
    latest = covisitation.source_feeds()
    selected = latest[~np.isin(train["user_id"].to_numpy()[latest], excluded)]
    users = train["user_id"].to_numpy()[selected]
    clock = train["timestamp"].to_numpy()[selected]
    if (len(users[users > 0]) != len(np.unique(users[users > 0]))
            or clock.max() >= min(s["timestamp"].min() for s in splits)):
        raise ValueError("Donor snapshots cross buyers or evaluation time")
    keys = np.unique(np.concatenate([flatten.read_flat(s, "cand_item_id") for s in ("val", "test")]))
    lookup = np.full(int(keys[-1])+1, -1, "i4")
    lookup[keys] = np.arange(len(keys), dtype="i4")
    _, _, starts, sizes = flatten.feed_layout(train)
    items = flatten.read_flat("train", "hist_item_id")
    types = flatten.read_flat("train", "hist_event_type")
    sample = selected[::max(1, len(selected)//64)]
    expected = {}
    for i in sample:
        for item, kind in zip(items[starts[i]:starts[i]+sizes[i]], types[starts[i]:starts[i]+sizes[i]], strict=True):
            if item < len(lookup) and lookup[item] >= 0:
                k = (int(lookup[item]), int(kind)-1)
                expected[k] = expected.get(k, 0) + 1
    counts = np.zeros((len(keys), 10), "i4")
    control = accumulate(sample, starts, sizes, items, types, lookup, counts)
    if (not expected or control != sum(expected.values()) or len(expected) != np.count_nonzero(counts)
            or any(counts[k] != v for k,v in expected.items())):
        raise ValueError("Event-type counts differ from direct source iteration")
    counts.fill(0)
    counted = int(accumulate(selected, starts, sizes, items, types, lookup, counts))
    totals = counts.sum(1, dtype="i8")
    if totals.sum() != counted or np.any(counts < 0):
        raise ValueError("Invalid accumulated event counts")
    table = pl.DataFrame(dict(item_id=keys, historical_events=totals.astype("i4"),
                              **{name:counts[:,j] for j,name in enumerate(COLUMNS[1:])}))
    tmp = output.with_suffix(".partial")
    table.write_parquet(tmp)
    tmp.replace(output)
    proof = dict(source="Latest eligible train snapshot per known buyer, each anonymous train feed",
                 donors=len(selected), excluded_known_users=len(excluded), source_events=int(sizes[selected].sum()),
                 max_source_timestamp=int(clock.max()), eval_first_timestamp=int(min(s["timestamp"].min() for s in splits)),
                 query_items=len(keys), query_items_with_history=int((totals > 0).sum()), matched_events=counted,
                 counts_by_type=counts.sum(0, dtype="i8").tolist(), numpy_check=dict(donors=len(sample), matched=control),
                 donors_sha=hashlib.sha256(selected.astype("<i8").tobytes()).hexdigest(), table_sha=digest(output))
    write_json(OUT/"receipt.json", proof)
    write_json(Path(__file__).with_name("event-counts.json"), proof)
    print(proof, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/"build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build()
