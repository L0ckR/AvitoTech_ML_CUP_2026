"""Smooth donor co-visits to candidate content using an exact kNN on each request's causal short list."""

import json
from pathlib import Path
from types import SimpleNamespace
import numba as nb
import numpy as np
from avito_ranker.data.flatten import (
    feed_layout,
    read_feeds,
    read_flat,
    read_item_embeddings,
)
from avito_ranker.features import covisitation
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_history_tree.features import OUT as EXACT, rewired
from ..dec05_global_panel.panel import OUT as TREE

OUT = TREE.parent / "dec05_global_semantic_neighbors"
NAMES = (
    "donor_neighbor_maxcos",
    "donor_neighbor_top",
    "donor_neighbor_smoothed",
    "donor_neighbor_hits",
)
K = 48
TRIGGERS = 24
HISTORY = 48
OCCURRENCES = 12
WINDOW = 12
BUCKETS = 8192


@nb.njit(parallel=True, cache=True)
def shortlist(
    query,
    ho,
    h,
    uid,
    ts,
    items_query,
    hpos,
    items,
    emb,
    starts,
    lengths,
    owners,
    times,
    first,
    count,
    seq,
    pos,
):
    ids = np.full((len(query), K), -1, np.int32)
    rows = ids.copy()
    weights = np.zeros((len(query), K), np.float32)
    for k in nb.prange(len(query)):
        f = query[k]
        seen = np.empty(HISTORY, np.int32)
        count_seen = 0
        triggers = 0
        keys = np.full(BUCKETS, -1, np.int32)
        lookup = np.empty(BUCKETS, np.int32)
        support = np.zeros(BUCKETS, np.float64)
        filled = np.empty(TRIGGERS * OCCURRENCES * WINDOW * 2, np.int32)
        filled_count = 0
        for hi in range(ho[f], ho[f] + min(HISTORY, h[f])):
            trigger = items_query[hi]
            if trigger <= 0 or trigger >= len(count) or count[trigger] == 0:
                continue
            duplicate = False
            for z in range(count_seen):
                if seen[z] == trigger:
                    duplicate = True
                    break
            if duplicate:
                continue
            seen[count_seen] = trigger
            count_seen += 1
            base = first[trigger]
            lo = base
            up = base + count[trigger]
            while lo < up:
                m = (lo + up) // 2
                if times[seq[m]] < ts[f]:
                    lo = m + 1
                else:
                    up = m
            if lo == base:
                continue
            triggers += 1
            wt = (0.95 ** hpos[hi]) / np.sqrt(1.0 + lo - base)
            for e in range(max(base, lo - OCCURRENCES), lo):
                donor = seq[e]
                if uid[f] > 0 and uid[f] == owners[donor]:
                    continue
                center = pos[e]
                head = starts[donor]
                for q in range(
                    max(0, center - WINDOW), min(lengths[donor], center + WINDOW + 1)
                ):
                    if q == center:
                        continue
                    item = items[head + q]
                    row = emb[head + q]
                    if item <= 0 or item == trigger or row < 0:
                        continue
                    bucket = (item * 2654435761) & (BUCKETS - 1)
                    while keys[bucket] >= 0 and keys[bucket] != item:
                        bucket = (bucket + 1) & (BUCKETS - 1)
                    if keys[bucket] < 0:
                        keys[bucket] = item
                        lookup[bucket] = row
                        filled[filled_count] = bucket
                        filled_count += 1
                    support[bucket] += wt / abs(q - center)
            if triggers == TRIGGERS:
                break
        slots = filled[:filled_count]
        if len(slots):
            order = np.argsort(-support[slots], kind="mergesort")
            for j in range(min(K, len(slots))):
                slot = slots[order[j]]
                ids[k, j] = keys[slot]
                rows[k, j] = lookup[slot]
                weights[k, j] = support[slot]
    return ids, rows, weights


def manual(f, ho, h, uid, ts, qitem, qpos, idx, items, emb, first, count):
    seen = set()
    triggers = 0
    found = {}
    for i in range(ho[f], ho[f] + min(HISTORY, h[f])):
        a = qitem[i]
        if a <= 0 or a >= len(count) or a in seen or count[a] == 0:
            continue
        seen.add(a)
        begin = first[a]
        end = begin + count[a]
        ds = idx.occ_sequence[begin:end]
        positions = idx.occ_position[begin:end]
        before = idx.times[ds] < ts[f]
        denom = np.sqrt(1.0 + before.sum())
        if not before.any():
            continue
        for donor, p in zip(
            ds[before][-OCCURRENCES:], positions[before][-OCCURRENCES:]
        ):
            if uid[f] > 0 and uid[f] == idx.users[donor]:
                continue
            for side in (-1, 1):
                for distance in range(1, WINDOW + 1):
                    q = int(p) + side * distance
                    if q < 0 or q >= idx.lengths[donor]:
                        continue
                    j = idx.starts[donor] + q
                    b = items[j]
                    row = emb[j]
                    if b <= 0 or b == a or row < 0:
                        continue
                    if b not in found:
                        found[b] = [row, 0.0]
                    found[b][1] += (0.95 ** int(qpos[i])) / denom / distance
        triggers += 1
        if triggers == TRIGGERS:
            break
    return found


def transform(cvec, crows, cids, donorbank, it, er, wt):
    out = np.zeros((len(crows), len(NAMES)), "f4")
    ok = (it > 0) & (er >= 0) & (wt > 0)
    if not ok.any():
        return out
    donor = donorbank[er[ok]].astype("f4")
    norm = np.linalg.norm(donor, axis=1)
    donor /= np.maximum(norm[:, None], 1.0e-6)
    weight = wt[ok]
    distinct = (
        (cids[:, None] != it[ok][None, :]) & (crows >= 0)[:, None] & (norm > 0)[None, :]
    )
    cosine = np.maximum(cvec @ donor.T, 0.0) * distinct
    kernel = (np.maximum(cosine - 0.25, 0.0) / 0.75) ** 2
    out[:, 0] = np.max(cosine, axis=1)
    out[:, 1] = np.max(kernel * weight[None, :] / (1.0 + weight[None, :]), axis=1)
    out[:, 2] = (kernel @ weight) / (1.0 + distinct @ weight)
    out[:, 3] = np.log1p(np.sum((cosine >= 0.5) * weight[None, :], axis=1))
    return out


def build():
    OUT.mkdir(exist_ok=True)
    receipt = json.loads((EXACT / "features.json").read_text())
    donors = np.load(EXACT / "donors-fidx.npy")
    assert digest(donors.astype("<i8")) == receipt["donors_sha256"]
    idx = covisitation.SequenceIndex([("train", donors, True)])
    tab = read_feeds("train")
    _, _, ho, h = feed_layout(tab)
    emb = np.full(len(idx.items), -1, "i4")
    covisitation._gather(
        donors, ho, h, read_flat("train", "hist_emb_idx"), idx.starts, emb
    )
    fake, fr = rewired(idx)
    alias = SimpleNamespace(
        items=emb,
        lengths=idx.lengths,
        starts=idx.starts,
        times=idx.times,
        users=idx.users,
    )
    fake_emb, fr2 = rewired(alias)
    assert fr == fr2 and fr["donor_pairing_sha256"] == receipt["donor_pairing_sha256"]
    first = np.zeros(int(idx.item_ids.max()) + 1, "i4")
    count = np.zeros_like(first)
    first[idx.item_ids] = idx.first
    count[idx.item_ids] = idx.count
    fields = (
        idx.starts,
        idx.lengths,
        idx.users,
        idx.times,
        first,
        count,
        idx.occ_sequence,
        idx.occ_position,
    )
    donorbank = read_item_embeddings("train")
    rep = dict(
        donor_sha256=receipt["donors_sha256"],
        unique_source_plus_policy_plus_donors=receipt[
            "unique_source_plus_policy_plus_donors"
        ],
        donor_events=len(idx.items),
        top_neighbors=K,
        query_history_limit=HISTORY,
        max_distinct_matched_triggers=TRIGGERS,
        max_prior_occurrences_per_trigger=OCCURRENCES,
        donor_window=WINDOW,
        rewiring=fr,
        splits={},
    )
    for s in ("train", "val", "test"):
        if (OUT / f"{s}.json").exists():
            rep["splits"][s] = json.loads((OUT / f"{s}.json").read_text())
            continue
        with np.load(EXACT / f"{s}-roster.npz") as rr:
            ids = rr["ids"]
            starts = rr["starts"]
        tab = read_feeds(s)
        co, n, ho, h = feed_layout(tab)
        uid = tab["user_id"].to_numpy()
        ts = tab["timestamp"].to_numpy()
        if s != "train":
            np.testing.assert_array_equal(ids, np.arange(len(tab)))
        np.testing.assert_array_equal(np.diff(starts), n[ids])
        qi, qp, ci, cr = (
            read_flat(s, name)
            for name in ("hist_item_id", "hist_hpos", "cand_item_id", "cand_emb_idx")
        )
        bank = read_item_embeddings(s)
        dest = {
            t: np.lib.format.open_memmap(
                OUT / f"{s}-{t}.pending",
                mode="w+",
                dtype="f4",
                shape=(int(starts[-1]), len(NAMES)),
            )
            for t in ("true", "shuffled")
        }
        cross = {
            t: dict(rows=0, positive=0, high_cosine=0, usable_feeds=0, cold_positive=0)
            for t in dest
        }
        exact = np.load(EXACT / f"{s}-true.npy", mmap_mode="r")
        manual_checks = 0
        for j in range(0, len(ids), 512):
            sel = ids[j : j + 512]
            local = {}
            for tag, items, rows in (
                ("true", idx.items, emb),
                ("shuffled", fake, fake_emb),
            ):
                a, b, c = shortlist(sel, ho, h, uid, ts, qi, qp, items, rows, *fields)
                local[tag] = a, b, c
                if j in (0, (len(ids) // 1024) * 512, ((len(ids) - 1) // 512) * 512):
                    for z in (0, int(np.argmax((c > 0).sum(axis=1)))):
                        expected = manual(
                            sel[z],
                            ho,
                            h,
                            uid,
                            ts,
                            qi,
                            qp,
                            idx,
                            items,
                            rows,
                            first,
                            count,
                        )
                        got = c[z, c[z] > 0].astype("f8")
                        np.testing.assert_allclose(
                            got,
                            sorted((v[1] for v in expected.values()), reverse=True)[:K],
                            atol=2e-6,
                            rtol=3e-5,
                        )
                        for item, row, weight in zip(a[z], b[z], c[z]):
                            if weight > 0:
                                assert expected[item][0] == row
                                np.testing.assert_allclose(
                                    weight, expected[item][1], atol=2e-6, rtol=3e-5
                                )
                        manual_checks += 1
            for z, f in enumerate(sel):
                sl = slice(co[f], co[f] + n[f])
                outsl = slice(starts[j + z], starts[j + z + 1])
                crow = cr[sl]
                candidates = ci[sl]
                vec = bank[crow.clip(0)].astype("f4")
                vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1.0e-6)
                for tag, (a, b, c) in local.items():
                    features = transform(
                        vec, crow, candidates, donorbank, a[z], b[z], c[z]
                    )
                    dest[tag][outsl] = features
                    obs = cross[tag]
                    positive = features[:, 2] > 0
                    obs["rows"] += len(crow)
                    obs["positive"] += int(positive.sum())
                    obs["high_cosine"] += int((features[:, 0] >= 0.5).sum())
                    obs["usable_feeds"] += int(positive.any())
                    obs["cold_positive"] += int(
                        (positive & (exact[outsl, 3] == 0)).sum()
                    )
                    if not np.isfinite(features).all():
                        raise ValueError("Nonfinite content score")
            if j % 8192 == 0:
                print("semantic", s, j, len(ids), cross["true"], flush=True)
        for tag, arr in dest.items():
            arr.flush()
            (OUT / f"{s}-{tag}.pending").replace(OUT / f"{s}-{tag}.npy")
        rec = rep["splits"][s] = dict(
            coverage=cross,
            query_feeds=len(ids),
            rows=int(starts[-1]),
            manual_shortlists=manual_checks,
            columns=NAMES,
        )
        json_out(OUT / f"{s}.json", rec)
    for path in (OUT / "features.json", Path(__file__).with_name("features.json")):
        json_out(path, rep)


if __name__ == "__main__":
    build()
