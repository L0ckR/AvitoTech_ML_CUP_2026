"""Directional model of moves between category × first-stage semantic code."""

import hashlib
import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import polars as pl
from research.semantic_ids_20261118.quantize import assign, load_vectors, unit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRAIN = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
VAL = Path("/tmp/avito-model-plan/real_val")
BOOK = ROOT / "research/semantic_ids_20261118/codebooks.npz"
CACHE = Path("/tmp/avito-intent-switch-039/teachers.npz")
CUTOFF = 1789603200  # 2026-09-17 00:00 UTC
K = 64
NODES = 54 * K
HISTORY = ["history__item_id", "history__category_id", "history__item_id__embedding_idx"]
WINDOW = 96


def encode_nodes(categories, vectors, centers):
    categories = np.asarray(categories, dtype=np.int32)
    vectors = np.asarray(vectors)
    if vectors.shape != (len(categories), centers.shape[1]):
        raise ValueError("Mismatched category and embedding rows")
    result = np.full(len(categories), -1, np.int32)
    for start in range(0, len(categories), 16384):
        stop = min(start + 16384, len(categories))
        values = unit(vectors[start:stop])
        cat = categories[start:stop]
        valid = (cat >= 0) & (cat < NODES // K) & values.any(axis=1)
        result[start:stop] = np.where(valid, cat * K + assign(values, centers), -1)
    return result


def load_sequences(centers):
    paths = sorted((TRAIN / "impressions").glob("*.parquet"))
    if len(paths) != 16:
        raise ValueError("Expected the 16 fully staged production shards")
    rusers = pl.scan_parquet(str(VAL / "impressions/*.parquet")).select("user_id").unique().collect()
    filtered = (pl.scan_parquet(paths).select("feed_id", "user_id", "timestamp")
                .filter((pl.col("user_id") > 0) & ~pl.col("user_id").is_in(rusers["user_id"].implode()))
                .sort("timestamp", "feed_id").unique("user_id", keep="first").collect())
    # Different user hash buckets also isolate production fit users from the later witness.
    group = pl.col("user_id").hash(20261120) % 5
    roster = filtered.filter(((pl.col("timestamp") < CUTOFF) & (group < 2)) |
                             ((pl.col("timestamp") >= CUTOFF) & (group >= 2)))
    raw = (pl.scan_parquet(paths).select("feed_id", *[pl.col(c).list.head(WINDOW) for c in HISTORY])
           .filter(pl.col("feed_id").is_in(roster["feed_id"].implode())).collect()
           .join(roster, on="feed_id", validate="1:1").sort("feed_id"))
    if len(raw) != len(roster) or raw["user_id"].n_unique() != len(roster):
        raise AssertionError("Wrong production user roster")
    vectors = load_vectors(TRAIN)
    fit, held = [], []
    for chunk in raw.iter_slices(2048):
        batch = chunk.select("feed_id", "timestamp", *HISTORY).explode(*HISTORY)
        batch = batch.filter((pl.col(HISTORY[0]) > 0) & (pl.col(HISTORY[2]) >= 0))
        ix = batch[HISTORY[2]].to_numpy()
        unique, lookup = np.unique(ix, return_inverse=True)
        nodes = np.full(len(unique), -1, np.int32)
        for start in range(0, len(unique), 16384):
            indexes = unique[start:start+16384]
            v = unit(vectors[indexes])
            nodes[start:start+len(indexes)] = np.where(v.any(axis=1), assign(v, centers), -1)
        code = nodes[lookup]
        cat = batch[HISTORY[1]].to_numpy().astype(np.int32)
        batch = batch.with_columns(pl.Series("node", np.where((cat >= 0) & (cat < NODES//K) & (code >= 0),
                                                               cat*K+code, -1))).filter(pl.col("node") >= 0)
        ids = batch[HISTORY[0]].to_numpy()
        feeds = batch["feed_id"].to_numpy()
        if not len(feeds):
            continue
        dedup = np.r_[True, (feeds[1:] != feeds[:-1]) | (ids[1:] != ids[:-1])]
        feeds, nodes, times = feeds[dedup], batch["node"].to_numpy()[dedup], batch["timestamp"].to_numpy()[dedup]
        starts = np.r_[0, np.flatnonzero(feeds[1:] != feeds[:-1]) + 1, len(feeds)]
        for lo, hi in zip(starts[:-1], starts[1:]):
            if hi-lo >= 4:
                (fit if times[lo] < CUTOFF else held).append(nodes[lo:hi].astype(np.int32, copy=True))
    return fit, held, {"production_shards": len(paths), "selected_single_user_snapshots": len(roster),
                       "randomized_users_excluded": rusers.filter(pl.col("user_id") > 0).height,
                       "fit_users": len(fit), "held_users": len(held), "cutoff": CUTOFF,
                       "fit_timestamp_max": int(roster.filter(pl.col("timestamp") < CUTOFF)["timestamp"].max()),
                       "held_timestamp_min": int(roster.filter(pl.col("timestamp") >= CUTOFF)["timestamp"].min()),
                       "fit_item_occurrences": sum(map(len,fit))}


@dataclass
class Teacher:
    logprior: np.ndarray
    stay: np.ndarray
    single_keys: np.ndarray
    single_counts: np.ndarray
    single_total: np.ndarray
    pair_keys: np.ndarray
    pair_counts: np.ndarray
    pair_context_keys: np.ndarray
    pair_total: np.ndarray


def bucket(length):
    return np.searchsorted([1,2,4,8],length).clip(0,4)


def fit_teacher(sequences, logprior, reverse):
    # A row represents one adjacent pair of distinct item IDs, including pairs sharing a node.
    keys_single, keys_pair = [], []
    all_exposures = np.zeros((NODES,5), np.int64)
    all_stays = np.zeros((NODES,5), np.int64)
    for seq in sequences:
        chrono = seq if reverse else seq[::-1]
        runs = np.r_[0, np.flatnonzero(chrono[1:] != chrono[:-1])+1]
        lengths = np.diff(np.r_[runs,len(seq)])
        prefix = (np.arange(len(seq)) - np.repeat(runs, lengths) + 1)[:-1]
        previous = np.repeat(np.r_[-1, chrono[runs[:-1]]], lengths)[:-1]
        cur, nxt = chrono[:-1], chrono[1:]
        switched = cur != nxt
        b = np.minimum(np.searchsorted([1,2,4,8],prefix),4)
        np.add.at(all_exposures, (cur,b),1)
        np.add.at(all_stays, (cur[~switched],b[~switched]),1)
        pair = cur.astype(np.int64)*NODES + nxt
        keys_single.append(pair[switched])
        valid = switched & (previous >= 0)
        keys_pair.append(previous[valid].astype(np.int64)*NODES*NODES + pair[valid])
    p_bucket = (all_stays.sum(0) + 1.) / (all_exposures.sum(0)+2.)
    stay = (all_stays + 24*p_bucket)/(all_exposures+24.)
    single, counts = np.unique(np.concatenate(keys_single),return_counts=True)
    triple, triples = np.unique(np.concatenate(keys_pair),return_counts=True)
    c_keys, starts = np.unique(triple // NODES, return_index=True)
    totals = np.add.reduceat(triples,starts)
    return Teacher(logprior, stay, single.astype(np.int32), counts.astype(np.int32),
                   np.bincount(single//NODES, weights=counts,minlength=NODES),
                   triple, triples.astype(np.int32), c_keys.astype(np.int32), totals.astype(np.int32))


def lookup(keys, counts, desired):
    j = np.searchsorted(keys, desired).clip(0,len(keys)-1)
    return np.where(keys[j] == desired, counts[j], 0)


def score_history(nodes_newest_first, candidate_nodes, teacher):
    history = np.asarray(nodes_newest_first)
    history = history[history >= 0]
    candidates = np.asarray(candidate_nodes,dtype=np.int64)
    result = np.zeros((len(candidates),2),np.float32)
    valid = (candidates >= 0) & (candidates < NODES)
    if not len(history) or not valid.any():
        return result
    curr = int(history[0])
    changes = np.flatnonzero(history != curr)
    length = int(changes[0]) if len(changes) else len(history)
    prev = int(history[length]) if len(changes) else -1
    dest = candidates[valid]
    stay = teacher.stay[curr,int(bucket(length))]
    prior = np.exp(teacher.logprior[dest]) / (1.-np.exp(teacher.logprior[curr]))
    edge = curr * NODES + dest
    first = (lookup(teacher.single_keys,teacher.single_counts,edge)+32*prior)/(teacher.single_total[curr]+32)
    if prev >= 0:
        context = prev*NODES+curr
        n_context = lookup(teacher.pair_context_keys, teacher.pair_total, context)
        count = lookup(teacher.pair_keys,teacher.pair_counts,context*NODES+dest)
        first = (count+24*first)/(n_context+24)
    same = dest == curr
    result[valid,0] = np.log(np.where(same,stay,(1.-stay)*first))
    result[valid,1] = np.where(same,0.,np.log(first))
    return result


def witness(held, forward, reverse):
    rows = []
    for seq in held:
        # Predict one latest valid historical listing per independent user from strictly older items.
        target = seq[:1]
        history = seq[1:]
        pred = np.vstack([score_history(history,target,t) for t in (forward,reverse)])
        rows.append([*pred[:,0], *pred[:,1], forward.logprior[target[0]], target[0]!=history[0]])
    v = np.asarray(rows)
    rng = np.random.default_rng(20261120)
    def compare(x):
        means = []
        for batch in range(40):
            means.extend(x[rng.integers(0,len(x),(50,len(x)))].mean(axis=1))
        return {"mean": float(x.mean()), "paired_user_ci95": np.quantile(means,[.025,.975]).tolist()}
    sw = v[:,5].astype(bool)
    return {"latest_item_support":len(held), "latest_item_switches":int(sw.sum()),
            "next_state_logloss":dict(zip(("forward","reverse","production_marginal"),(-v[:,[0,1,4]].mean(0)).tolist())),
            "forward_reduction_vs_reverse_nats":compare(v[:,0]-v[:,1]),
            "conditional_destination_logloss":dict(zip(("forward","reverse"),(-v[sw,2:4].mean(0)).tolist())),
            "conditional_forward_reduction_vs_reverse_nats":compare(v[sw,2]-v[sw,3])}


def build():
    centers = np.load(BOOK)["first"]
    fit, held, coverage = load_sequences(centers)
    freq = np.bincount(np.concatenate(fit),minlength=NODES)
    logprior = np.log((freq+.5)/(freq.sum()+.5*NODES))
    forward, reverse = [fit_teacher(fit,logprior,b) for b in (False,True)]
    for t in (forward,reverse):
        row = score_history(fit[0],np.arange(NODES),t)
        np.testing.assert_allclose(np.exp(row[:,0]).sum(),1.,atol=2e-6)
    captured = witness(held,forward,reverse)
    coverage.update({"forward_distinct_edges":len(forward.single_keys),"forward_distinct_triples":len(forward.pair_keys),
                     "procedure":"head(96), remove missing or invalid ID/vector/category, then collapse consecutive identical IDs; 4+ remaining listings; earliest snapshot per user; early hash buckets 0,1 vs late 2,3,4.",
                     "codebook_sha256":hashlib.sha256(BOOK.read_bytes()).hexdigest(), "witness":captured})
    HERE.joinpath("production.json").write_text(json.dumps(coverage,indent=2,allow_nan=False)+"\n")
    packed = {"centers":centers}
    for name,t in (("forward",forward),("reverse",reverse)):
        packed.update({name+"_"+f.name:getattr(t,f.name) for f in fields(t)})
    CACHE.parent.mkdir(parents=True,exist_ok=True)
    tmp = CACHE.with_suffix(".partial.npz")
    np.savez_compressed(tmp,**packed)
    tmp.replace(CACHE)
    print(json.dumps(coverage),flush=True)
    return centers,forward,reverse


def load_teachers():
    if not CACHE.exists():
        return build()
    with np.load(CACHE) as buf:
        return (buf["centers"], *[Teacher(**{f.name:buf[name+"_"+f.name] for f in fields(Teacher)})
                                  for name in ("forward","reverse")])


if __name__ == "__main__":
    build()
