"""Transfer independent action witnesses to exposure-based listing substitutes."""
import json
from collections import defaultdict

import numpy as np
import polars as pl

from .data import ACTIONS, FILES, KEYS, WORK
from ..exact_covisits.recent.evaluate import arrays

ITEM_COLS = ["item_id", "category_id", "degree", "head", "reached", "aliases", "across", "above75", "identical"]
PAIR_COLS = ["item_id", "alias", "alias_degree", "shared", "cross", "same_risk",
             "alias_head", "alias_reached", "strict"]
SEED = 21410


def graph():
    raw = np.fromfile(WORK / "items.bin", dtype=np.int32).reshape(-1, len(ITEM_COLS))
    items = pl.DataFrame(raw, schema=ITEM_COLS, orient="row")
    assert items.select(KEYS[1]).n_unique() == len(items)
    raw = np.fromfile(WORK / "aliases.bin", dtype=np.int32).reshape(-1, len(PAIR_COLS))
    pairs = pl.DataFrame(raw, schema=PAIR_COLS, orient="row")
    pairs = pairs.join(items.select("item_id", "category_id", "degree"), on="item_id", validate="m:1", maintain_order="left")
    assert pairs.select((pl.col("item_id") != pl.col("alias")).all()).item()
    assert pairs.select((3*pl.col("shared") >= pl.col("degree") + pl.col("alias_degree")).all()).item()
    assert pairs.filter(pl.col("strict") == 1)["cross"].min() >= 2
    return items, pairs


def alias_actions(pairs):
    listings = np.sort(pairs["alias"].unique().to_numpy())
    action_roster = pl.read_parquet(ACTIONS / "donors.parquet").sort("feed_id")
    keys = action_roster["feed_id"].to_numpy()
    docs = action_roster["doc"].to_numpy()
    a = pl.Series(listings).implode()
    edges = []
    for j, part in enumerate(FILES):
        raw = pl.read_parquet(part, columns=["feed_id", "history__item_id"])
        q = raw["feed_id"].to_numpy()
        d = np.searchsorted(keys, q).clip(max=len(keys)-1)
        use = keys[d] == q
        tab = raw.filter(use).select(
            pl.col("history__item_id").list.eval(pl.element().filter(pl.element().is_in(a))).alias("id"),
        ).with_columns(pl.Series("doc", docs[d[use]]))
        rows = tab.explode("id").drop_nulls("id").unique()
        index = np.searchsorted(listings, rows["id"].to_numpy()).astype(np.uint64)
        docs_in = rows["doc"].to_numpy().astype(np.uint64)
        edges.append((index << np.uint64(32)) | docs_in)
        if (j+1) % 128 == 0:
            print("Read action shards", j+1, flush=True)
    packed = np.concatenate(edges)
    packed.sort()
    assert (packed[1:] > packed[:-1]).all()
    n = np.bincount((packed >> np.uint64(32)).astype(np.int64), minlength=len(listings))
    offsets = np.r_[0, n.cumsum(dtype=np.int64)]
    unique_docs = packed.astype(np.int32)

    # Recompute shared terms against the independently built two-period bank.
    clean = ACTIONS / "val"
    all_terms = np.load(clean / "terms.npy", mmap_mode="r")
    all_spans = np.load(clean / "indptr.npy", mmap_mode="r")
    all_docs = np.load(clean / "docs.npy", mmap_mode="r")
    index = np.searchsorted(all_terms, listings).clip(max=len(all_terms)-1)
    common = all_terms[index] == listings
    for j in np.flatnonzero(common):
        k = index[j]
        np.testing.assert_array_equal(unique_docs[offsets[j]:offsets[j+1]], all_docs[all_spans[k]:all_spans[k+1]])
    return listings, offsets, unique_docs, int(common.sum())


def count_bin(n):
    return n if n < 8 else 5 + int(n).bit_length()


def matched_donors(pairs, listings, pop):
    info = (pairs.group_by("alias", "category_id").agg(pl.first("alias_degree", "alias_head", "alias_reached"))
            .sort("alias", "category_id"))
    pools = defaultdict(list)
    donor_meta = {}
    for listing, cat, degree, head, reach in info.iter_rows():
        k = np.searchsorted(listings, listing)
        key = (cat, count_bin(degree), count_bin(pop[k]),
               min(3, 4 * head // degree), min(3, 4 * reach // degree))
        pools[key].append(listing)
        donor_meta[listing, cat] = key
    rng = np.random.default_rng(SEED)
    for group in pools.values():
        rng.shuffle(group)
    forbidden = defaultdict(set)
    for owner, alias in pairs.select("item_id", "alias").iter_rows():
        forbidden[owner].add(alias)
    placebo = []
    for row in pairs.iter_rows(named=True):
        owner, alias, cat = (row[k] for k in ("item_id", "alias", "category_id"))
        key = donor_meta[alias, cat]
        choices = pools[key]
        position = (int(owner)*11400714819323198485 + alias) % len(choices)
        found = -1
        for step in range(len(choices)):
            candidate = choices[(position + step) % len(choices)]
            if candidate != owner and candidate not in forbidden[owner]:
                found = candidate
                assert donor_meta[candidate, cat] == key
                break
        placebo.append(found)
    return pairs.with_columns(pl.Series("matched", placebo, dtype=pl.Int32))


def predict(items, pairs, pid, poff, pdocs):
    path = ACTIONS / "val"
    keys, old, recent = arrays("val")
    terms, q_off, q_i, h_off, h_i, hist_off, hist_doc, excluded = [
        np.load(path / f"{name}.npy", mmap_mode="r") for name in
        ["terms", "query_off", "query_item", "hist_off", "history", "indptr", "docs", "excluded_doc"]
    ]
    assert (excluded < 0).all()
    query_items = terms[q_i]
    np.testing.assert_array_equal(query_items, keys["item_id"])
    direct = old | recent
    vals = (keys.join(items.select("item_id", "degree", "head", "reached", "aliases", "across", "above75", "identical"),
                      on="item_id", how="left", validate="m:1", maintain_order="left").fill_null(0))
    gs = {}
    for anchor, donor, control, shared, dc, dd, risk, arm in pairs.select(
        "item_id", "alias", "matched", "shared", "degree", "alias_degree", "same_risk", "strict"
    ).iter_rows():
        gs.setdefault(anchor, []).append((donor, control, shared/(dc+dd-shared), risk, arm))
    p_index = {x: j for j, x in enumerate(pid.tolist())}
    names = ["eligible", "paired", "any_real", "paired_real", "paired_shuffled", "max_j", "max_joint_reach",
             "has_across_alias", "across_real", "across_paired", "across_paired_real", "across_paired_shuffle"]
    result = np.zeros((len(keys), len(names)), dtype=np.float32)
    query_feeds = np.repeat(np.arange(len(q_off)-1), np.diff(q_off))
    posi = np.flatnonzero((vals["aliases"].to_numpy() > 0) & ~direct)
    split = np.r_[0, np.flatnonzero(np.diff(query_feeds[posi]))+1, len(posi)]
    first = np.full(1+max(hist_doc.max(), pdocs.max()), -1, dtype=np.int32)
    owner = np.full(len(first), -1, dtype=np.int32)
    for begin, end in zip(split[:-1], split[1:]):
        rows = posi[begin:end]
        q = query_feeds[rows[0]]
        own = set(query_items[q_off[q]:q_off[q+1]])
        history = h_i[h_off[q]:h_off[q+1]]
        hist_items = set(terms[history])
        blocked = own | hist_items
        for h in history:
            hd = hist_doc[hist_off[h]:hist_off[h+1]]
            listing = terms[h]
            updated = owner[hd] == q
            first[hd] = np.where(updated, -2, listing)
            owner[hd] = q

        def corroborated(alias, target):
            k = p_index[alias]
            docs = pdocs[poff[k]:poff[k+1]]
            return bool(np.any((owner[docs] == q) & (first[docs] != target)))

        for pos in rows:
            target = query_items[pos]
            for actual, sham, overlap, both_risk, arm in gs[target]:
                if actual in blocked:
                    continue
                confirmed = corroborated(actual, target)
                r = result[pos]
                if arm == 0:
                    r[0] = 1
                    r[2] = max(r[2], confirmed)
                    r[5] = max(r[5], overlap)
                    r[6] = max(r[6], both_risk)
                    if sham > 0 and sham not in blocked:
                        r[1] = 1
                        r[3] = max(r[3], confirmed)
                        r[4] = max(r[4], corroborated(sham, target))
                else:
                    r[7] = 1
                    r[8] = max(r[8], confirmed)
                    if sham > 0 and sham not in blocked:
                        r[9] = 1
                        r[10] = max(r[10], confirmed)
                        r[11] = max(r[11], corroborated(sham, target))
    out = vals.hstack(pl.DataFrame(result, schema=names, orient="row"))
    assert (out["paired_real"] <= out["any_real"]).all()
    assert not out.filter(direct).select(pl.any_horizontal(pl.col(names) > 0).any()).item()
    out.write_parquet(WORK / "coverage.parquet")
    return {k: int((out[k] > 0).sum()) for k in names}


def main():
    items, pairs = graph()
    pid, poff, pdocs, checks = alias_actions(pairs)
    pairs = matched_donors(pairs, pid, np.diff(poff))
    stats = {"unique_candidate_graph_ids": len(items), "candidate_graph_ids_with_degree_two": int((items["degree"]>=2).sum()),
             "candidate_graph_ids_with_any_alias": int((items["aliases"]>0).sum()),
             "candidate_graph_ids_with_any_cross_slate_alias": int((items["across"]>0).sum()),
             "candidate_graph_ids_with_jaccard_ge_075": int((items["above75"]>0).sum()),
             "candidate_graph_ids_with_identical_prior_audience": int((items["identical"]>0).sum()),
             "all_qualified_broad_pairs": int(items["aliases"].sum()),
             "all_qualified_across_pairs": int(items["across"].sum()),
             "alias_action_postings": len(pdocs), "alias_actions_agree_with_independent_ledger": checks,
             "distinct_alias_terms": len(pid), "alias_terms_with_action_support": int((np.diff(poff)>0).sum()),
             "paired_alias_slots": int((pairs["matched"]>0).sum()), "retained_alias_slots": len(pairs)}
    stats["coverage_rows_all"] = predict(items, pairs, pid, poff, pdocs)
    pairs.write_parquet(WORK / "matched_aliases.parquet")
    np.savez(WORK / "alias_actions.npz", listing=pid, offset=poff, docs=pdocs)
    (WORK / "transfer.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    main()
