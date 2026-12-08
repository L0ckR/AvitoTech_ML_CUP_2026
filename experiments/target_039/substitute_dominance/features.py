"""Measure pairwise attribute dominance against close substitutes in each original slate."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.old_interest_tenth.features import CANDIDATES
from experiments.target_039.retrieval.measure import VAL, item_vectors, load_vectors

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-substitute-dominance")
FIELDS = [f"f{i}" for i in range(1, 6)]
PAIRS = list(itertools.combinations(range(5), 2))
QUADRANTS = ("pp", "pm", "mp", "mm")
MIN_COSINE = .72
MAX_PEERS = 8
SEED = 20261120
KEYS = ["feed_id", "item_id"]


def load_slate_fields(split):
    base = (pl.scan_parquet(CANDIDATES)
            .filter(pl.col("wave") == 0 if split == "fit" else pl.col("wave") > 0)
            .select(*KEYS, "rank", "feed_size").collect())
    feed_ids = base["feed_id"].unique().cast(pl.Int32)
    cols = ["item_id", "category_id", "item_id__embedding_idx", *FIELDS]
    raw = (pl.scan_parquet(str(VAL / "impressions/*.parquet")).select("feed_id", *cols)
           .filter(pl.col("feed_id").is_in(feed_ids.implode())).explode(*cols)
           .with_columns(pl.col(KEYS).cast(pl.Int64)).collect())
    frame = base.join(raw, on=KEYS, how="left", validate="1:1").sort(KEYS)
    expected = (726714, 7533) if split == "fit" else (662210, 6880)
    if (len(frame), frame["feed_id"].n_unique()) != expected or len(frame) != len(raw):
        raise ValueError("Unexpected candidate roster")
    if frame.null_count().to_numpy().any() or not frame.select(pl.col(FIELDS).is_finite().all()).to_numpy().all():
        raise ValueError("Missing or nonfinite fields in official slates")
    return frame


def matched_cycle(strata, valid, rng):
    """Create independent derangement cycles within geometry-eligible peer strata."""
    mapping = np.arange(len(strata))
    shuffled = rng.permutation(np.flatnonzero(valid))
    ordered = shuffled[np.argsort(strata[shuffled], kind="stable")]
    if len(ordered):
        starts = np.r_[0, np.flatnonzero(np.diff(strata[ordered]) != 0) + 1]
        ends = np.r_[starts[1:] - 1, len(ordered) - 1]
        successors = np.roll(ordered, -1)
        successors[ends] = ordered[starts]
        mapping[ordered] = successors
    return mapping


def neighbors(feed, items, ranks, category, vectors):
    n = len(items)
    # Sorted item IDs make the stable similarity sort break ties by item ID.
    if np.any(items[1:] <= items[:-1]) or not np.array_equal(np.sort(ranks), np.arange(1,n+1)):
        raise ValueError("Invalid within-feed order")
    sim = vectors @ vectors.T
    valid = np.any(vectors != 0, axis=1) & (items > 0)
    allowed = (category[:, None] == category) & (sim >= MIN_COSINE)
    allowed &= valid[:, None] & valid
    np.fill_diagonal(allowed, False)
    width = min(n, MAX_PEERS)
    true = np.argsort(np.where(allowed, -sim, np.inf), axis=1, kind="stable")[:, :width]
    active = np.take_along_axis(allowed, true, axis=1)
    strata = category.astype(np.int64) * 4 + (4 * (ranks.astype(np.int64)-1)) // n
    mapping = matched_cycle(strata, valid, np.random.default_rng([SEED,int(feed)]))
    donor = mapping[true]
    rows = np.arange(n)[:,None]
    # Removing each anchor from its stratum's cycle preserves the one-to-one mapping on its peers.
    donor = np.where(donor == rows, mapping[:,None], donor)
    if np.any((strata[donor] != strata[true]) & active) or np.any((donor == rows) & active):
        raise ValueError("Control peer crossed a stratum or coincided with the anchor")
    true = np.where(active, true, -1)
    donor = np.where(active, donor, -1)
    if width > 1:
        sorted_donor = np.sort(donor, axis=1)
        if np.any((np.diff(sorted_donor,axis=1) == 0) & (sorted_donor[:,1:] >= 0)):
            raise ValueError("Duplicate peer in the control neighborhood")
    overlap = ((true[:,:,None] == donor[:,None,:]) & active[:,:,None]).any(axis=2)
    stats = np.array([active.sum(), ((true != donor) & active).sum(), overlap.sum(),
                      np.where(active, sim[rows,true], 0).sum(dtype=np.float64),
                      np.where(active, sim[rows,donor], 0).sum(dtype=np.float64)])
    return true, donor, stats


def dominance_table():
    """Index by 3*(sign of first difference + 1) + sign of second difference + 1."""
    result = np.zeros((9, 4), dtype=np.uint8)
    for a, b in itertools.product((-1, 0, 1), repeat=2):
        for j,(direction_a,direction_b) in enumerate(itertools.product((1,-1),repeat=2)):
            x, y = a*direction_a, b*direction_b
            result[(a+1)*3+b+1,j] = x >= 0 and y >= 0 and (x > 0 or y > 0)
    return result


def count_comparisons(values, neighbors, prefix):
    table = dominance_table()
    singles = np.empty((len(values),5), dtype=np.uint8)
    counts = np.empty((len(values),len(PAIRS),4), dtype=np.uint8)
    for start in range(0,len(values),8192):
        block = slice(start,start+8192)
        rows = neighbors[block]
        active = rows >= 0
        signs = np.sign(values[block,None,:] - values[np.maximum(rows,0)]).astype(np.int8)
        singles[block] = ((1 + signs) * active[:,:,None]).sum(axis=1)
        for j,(x,y) in enumerate(PAIRS):
            code = (signs[:,:,x]+1)*3 + signs[:,:,y]+1
            counts[block,j] = (table[code] * active[:,:,None]).sum(axis=1)
    features = {f"{prefix}_single_{name}": singles[:,i] for i,name in enumerate(FIELDS)}
    for j,(x,y) in enumerate(PAIRS):
        for idx,suffix in enumerate(QUADRANTS):
            features[f"{prefix}_dom_{FIELDS[x]}_{FIELDS[y]}_{suffix}"] = counts[:,j,idx]
    return features


def materialize(split, output=None):
    frame = load_slate_fields(split)
    store = load_vectors(VAL)
    indices, items, rank, category = (frame[k].to_numpy() for k in ["item_id__embedding_idx","item_id","rank","category_id"])
    if np.any(indices >= len(store)) or np.any(indices < -1):
        raise ValueError("Invalid split-local embedding index")
    feeds, starts, sizes = np.unique(frame["feed_id"], return_index=True, return_counts=True)
    if not np.array_equal(frame["feed_size"].to_numpy(), np.repeat(sizes,sizes)):
        raise ValueError("Incomplete within-feed roster")
    true = np.full((len(frame), MAX_PEERS), -1, dtype=np.int32)
    donor = np.full_like(true, -1)
    summary = np.zeros(5,np.float64)
    for feed,start,size in zip(feeds, starts, sizes, strict=True):
        rows = slice(start,start+size)
        v = item_vectors(indices[rows], items[rows], store)
        a,b,s = neighbors(feed, items[rows], rank[rows], category[rows], v)
        true[rows,:a.shape[1]] = np.where(a>=0,start+a,-1)
        donor[rows,:b.shape[1]] = np.where(b>=0,start+b,-1)
        summary += s
    k = (true >= 0).sum(axis=1).astype(np.uint8)
    if not np.array_equal(k, (donor >= 0).sum(axis=1)):
        raise ValueError("Control changed substitution opportunities")
    values = frame.select(FIELDS).to_numpy(order="c")
    attrs = {"neighbor_count":k}
    attrs.update(count_comparisons(values, true, "true"))
    attrs.update(count_comparisons(values, donor, "placebo"))
    result = frame.select(KEYS).hstack(pl.DataFrame(attrs))
    dest = output or WORK / f"{split}.parquet"
    dest.parent.mkdir(exist_ok=True,parents=True)
    partial = dest.with_suffix(".partial")
    result.write_parquet(partial, compression="zstd")
    partial.replace(dest)
    edges, changed, intersection, cosine_true, cosine_donor = summary
    report = {"split":split,"feeds":len(feeds),"rows":len(frame),"coverage_candidates":int((k>0).sum()),
              "feeds_with_neighbors":int(np.maximum.reduceat(k,starts).astype(bool).sum()),
              "peer_count_histogram":np.bincount(k,minlength=MAX_PEERS+1).tolist(),
              "edges":int(edges),"slot_reassignments":int(changed),"neighbor_set_intersection":int(intersection),
              "slot_changes_fraction":float(changed/edges),"set_turnover_fraction":float(1-intersection/edges),
              "mean_true_cosine":float(cosine_true/edges),"mean_control_cosine":float(cosine_donor/edges),
              "file_sha256":digest(dest),"bytes":dest.stat().st_size}
    (HERE / f"{split}-features.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("fit","held"), default="fit")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    materialize(args.split, args.output)
