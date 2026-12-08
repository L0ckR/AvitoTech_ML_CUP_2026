"""Recompute chronological co-visits and typed popularity with a completely independent global donor roster."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.data.flatten import feed_layout, read_feeds, read_flat
from avito_ranker.features import covisitation
from ..dec04_bounded_features.covis import NAMES, score
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_panel.panel import GLOBAL, OUT as TREE, STORE
from ..fdx_pilot.train import write_array
from .placebo import score_neighbors

OUT = TREE.parent / "dec05_global_history_tree"
SEED = 512823
BUDGET = 65536
ARMS = ("adapted", "uniform")


def select():
    tab = read_feeds("train")
    uid = tab["user_id"].to_numpy()
    ts = tab["timestamp"].to_numpy()
    with np.load(GLOBAL) as z:
        full = z["roster"]
        pilot = full[z["pilot"]]
    ranker = np.union1d(*[np.load(TREE / f"{k}-fidx.npy") for k in ARMS])
    calibration = np.load(TREE / "offset-calibration-fidx.npy")
    targets = np.union1d(ranker, calibration)
    assert np.isin(targets, full).all()
    forbidden = np.unique(
        np.r_[
            uid[targets],
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    good = full[
        (~np.isin(uid[full], forbidden[forbidden > 0])) & (~np.isin(full, targets))
    ]
    good = good[np.lexsort((good, ts[good]))]
    known = good[uid[good] > 0]
    _, first = np.unique(uid[known], return_index=True)
    pool = np.sort(np.r_[known[first], good[uid[good] <= 0]])
    donors = np.random.default_rng(SEED).choice(pool, BUDGET, replace=False)
    donors = donors[np.lexsort((donors, ts[donors]))]
    used = np.union1d(np.union1d(targets, pilot), donors)
    assert len(used) <= 630241 and np.isin(used, full).all()
    with np.load(STORE / "train/roster.npz") as cached:
        cache_union = np.union1d(used, cached["ids"])
    assert len(cache_union) <= 630241 and np.isin(cache_union, full).all()
    assert (
        not np.isin(uid[donors], forbidden[forbidden > 0]).any()
        and not np.intersect1d(donors, targets).size
    )
    assert np.all(np.diff(ts[donors]) >= 0)
    write_array(OUT / "donors-fidx.npy", donors)
    scope = dict(
        global_roster=len(full),
        global_sha256=digest(full.astype("<i8")),
        pilot=len(pilot),
        ranker_feeds=len(ranker),
        correction=len(calibration),
        unique_source_plus_policy_plus_donors=len(used),
        unique_including_every_preextracted_source_matrix_feed=len(cache_union),
        donors=len(donors),
        donor_known_buyers=int((uid[donors] > 0).sum()),
        donor_anonymous=int((uid[donors] <= 0).sum()),
        donors_sha256=digest(donors.astype("<i8")),
        overlap_with_source_targets=0,
        overlap_with_known_eval_buyers=0,
        time_rule="Only donor timestamps strictly lower than query, with other known buyer; every donor strictly predates all validation and test queries. First available eligible snapshot per known buyer in donor pool, to avoid picking snapshots by future revisits.",
        seed=SEED,
    )
    assert ts[donors].max() < min(
        read_feeds(s)["timestamp"].min() for s in ("val", "test")
    )
    return tab, donors, ranker, scope


def rewired(index):
    rng = np.random.default_rng(SEED + 1)
    n = index.lengths
    output = np.zeros_like(index.items)
    selected = np.full(len(n), -1, "i4")
    # Prefer donor histories in the same 16-event length bin, with recent strictly earlier snapshots.
    cell = (n - 1).clip(0) // 16
    for k in np.unique(cell):
        ids = np.flatnonzero((cell == k) & (n > 0))
        t = index.times[ids]
        eligible = np.searchsorted(t, t, side="left")
        for f, end in zip(ids, eligible):
            if end <= 0:
                continue
            alt = ids[rng.integers(max(0, end - 64), end)]
            assert index.times[alt] < index.times[f]
            assert index.users[f] <= 0 or index.users[f] != index.users[alt]
            selected[f] = alt
            take = np.arange(n[f], dtype="i8") * n[alt] // n[f]
            output[index.starts[f] : index.starts[f] + n[f]] = index.items[
                index.starts[alt] + take
            ]
    ok = selected >= 0
    return output, dict(
        rewired_nonempty_histories=int(ok.sum()),
        original_nonempty_histories=int((n > 0).sum()),
        median_seconds_earlier=float(
            np.median(index.times[ok] - index.times[selected[ok]])
        ),
        no_equal_or_future_time=True,
        donor_pairing_sha256=digest(selected),
    )


def manual(
    f, z, co, n, ho, h, uid, ts, ci, hi, hpos, index, events, first, count, items
):
    item = ci[co[f] + z]
    if item <= 0 or item >= len(first) or count[item] == 0:
        return np.zeros(8)
    d = dict()
    for j in range(ho[f], ho[f] + h[f]):
        if hi[j] > 0:
            d[hi[j]] = max(d.get(hi[j], 0), 0.95 ** int(hpos[j]))
    left = first[item]
    end = left + count[item]
    seq = index.occ_sequence[left:end]
    positions = index.occ_position[left:end]
    keep = index.times[seq] < ts[f]
    seq, positions = seq[keep][-3000:], positions[keep][-3000:]
    totals = np.zeros(5, "i8")
    affinity = 0.0
    for s, pt in zip(seq, positions):
        if uid[f] > 0 and index.users[s] == uid[f]:
            continue
        totals[0] += 1
        event = events[index.starts[s] + pt]
        if 1 <= event <= 4:
            totals[event] += 1
        for q in range(max(0, pt - 20), min(index.lengths[s], pt + 21)):
            if q == pt:
                continue
            neighbor = items[index.starts[s] + q]
            if neighbor > 0 and neighbor != item:
                affinity += d.get(neighbor, 0.0) / abs(int(q - pt))
    return np.r_[
        affinity,
        totals[0] if h[f] > 0 else 0,
        affinity / np.sqrt(1 + totals[0]),
        totals,
    ]


def build():
    OUT.mkdir(exist_ok=True)
    tab, donors, ranker, scope = select()
    idx = covisitation.SequenceIndex([("train", donors, True)])
    _, _, histoff, nh = feed_layout(tab)
    events = np.empty(len(idx.items), "i1")
    covisitation._gather(
        donors, histoff, nh, read_flat("train", "hist_event_type"), idx.starts, events
    )
    assert np.all(np.diff(idx.times) >= 0) and np.all(idx.lengths <= 256)
    placebo, receipt = rewired(idx)
    scope.update(receipt, item_count=len(idx.item_ids), donor_events=len(idx.items))
    top = int(idx.item_ids.max())
    first = np.zeros(top + 1, "i4")
    count = np.zeros_like(first)
    first[idx.item_ids] = idx.first
    count[idx.item_ids] = idx.count
    fields = (
        events,
        idx.starts,
        idx.lengths,
        idx.users,
        idx.times,
        first,
        count,
        idx.occ_sequence,
        idx.occ_position,
    )
    print("history index", scope, flush=True)
    parts = {}
    for s in ("train", "val", "test"):
        if (OUT / f"{s}.json").exists():
            parts[s] = json.loads((OUT / f"{s}.json").read_text())
            continue
        tab = read_feeds(s)
        co, n, ho, h = feed_layout(tab)
        ids = ranker if s == "train" else np.arange(len(n))
        assert np.all(h[ids] <= 256)
        starts = np.r_[0, n[ids].cumsum()]
        np.savez(OUT / f"{s}-roster.npz", ids=ids, starts=starts)
        uid = tab["user_id"].to_numpy()
        ts = tab["timestamp"].to_numpy()
        ci, hi, hpos = [
            read_flat(s, name) for name in ("cand_item_id", "hist_item_id", "hist_hpos")
        ]
        outputs = []
        for tag, d in (("true", 8), ("shuffled", 2)):
            outputs.append(
                np.lib.format.open_memmap(
                    OUT / f"{s}-{tag}.pending",
                    mode="w+",
                    dtype="f4",
                    shape=(int(starts[-1]), d),
                )
            )
        nonzero = np.zeros(10, "i8")
        checks = 0
        for j in range(0, len(ids), 512):
            sel = ids[j : j + 512]
            off = starts[j : j + len(sel)] - starts[j]
            span = slice(starts[j], starts[j + len(sel)])
            shape = (span.stop - span.start, len(NAMES))
            actual = np.zeros(shape, "f4")
            shuf = np.zeros_like(actual)
            score(
                sel,
                co,
                n,
                ho,
                h,
                uid,
                ts,
                ci,
                hi,
                hpos,
                off,
                actual,
                idx.items,
                *fields,
            )
            shuf[:] = actual
            score_neighbors(
                sel,
                co,
                n,
                ho,
                h,
                uid,
                ts,
                ci,
                hi,
                hpos,
                off,
                shuf,
                placebo,
                *fields[1:],
            )
            if not np.isfinite(actual).all() or not np.isfinite(shuf).all():
                raise ValueError("Nonfinite history score")
            np.testing.assert_array_equal(
                actual[:, [1, 3, 4, 5, 6, 7]], shuf[:, [1, 3, 4, 5, 6, 7]]
            )
            if j in (0, (len(ids) // 1024) * 512, ((len(ids) - 1) // 512) * 512):
                candidates = np.flatnonzero(actual[:, 0] > 0)[:6]
                if not len(candidates):
                    candidates = np.flatnonzero(actual[:, 3] > 0)[:6]
                for row in np.r_[candidates, np.arange(min(3, len(actual)))]:
                    k = np.searchsorted(off, row, side="right") - 1
                    f = sel[k]
                    z = row - off[k]
                    for current, items in ((actual, idx.items), (shuf, placebo)):
                        ref = manual(
                            f,
                            z,
                            co,
                            n,
                            ho,
                            h,
                            uid,
                            ts,
                            ci,
                            hi,
                            hpos,
                            idx,
                            events,
                            first,
                            count,
                            items,
                        )
                        np.testing.assert_allclose(
                            current[row], ref, rtol=2e-5, atol=2e-6
                        )
                        checks += 1
            fake = shuf[:, [0, 2]]
            outputs[0][span] = actual
            outputs[1][span] = fake
            nonzero += np.r_[(actual > 0).sum(0), (fake > 0).sum(0)]
            if j % 8192 == 0:
                print("history", s, j, len(ids), flush=True)
        for tag, arr in zip(("true", "shuffled"), outputs):
            arr.flush()
            (OUT / f"{s}-{tag}.pending").replace(OUT / f"{s}-{tag}.npy")
        parts[s] = dict(
            feeds=len(ids),
            rows=int(starts[-1]),
            nonzero=nonzero.tolist(),
            manual_checks=checks,
            features=list(NAMES),
            shuffled_columns=[NAMES[0], NAMES[2]],
            fidx_sha256=digest(ids.astype("<i8")),
        )
        json_out(OUT / f"{s}.json", parts[s])
    scope["splits"] = parts
    for path in (OUT / "features.json", Path(__file__).with_name("features.json")):
        json_out(path, scope)


if __name__ == "__main__":
    build()
