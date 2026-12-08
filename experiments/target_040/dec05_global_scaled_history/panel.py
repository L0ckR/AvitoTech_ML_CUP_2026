"""Freeze the 64k network rosters and rebuild the bounded donor panel against all enlarged arms."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.data.flatten import read_feeds
from . import raw
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_e125.mixed_scale import SCALED
from ..dec05_global_history_tree.features import OUT as FORMER
from ..dec05_global_panel.panel import ARMS, GLOBAL, OUT as TREE, STORE
from ..fdx_pilot.train import write_array

OUT = TREE.parent / "dec05_global_scaled_history"
SIZE = 65536


def arms():
    return {a: np.load(SCALED.parent / f"scaling/{a}-{SIZE}-fidx.npy") for a in ARMS}


def make():
    table = read_feeds("train")
    uid, ts, h = [table[k].to_numpy() for k in ("user_id", "timestamp", "H")]
    eval_users = np.unique(
        np.concatenate([read_feeds(s)["user_id"].to_numpy() for s in ("val", "test")])
    )
    src = arms()
    current = np.union1d(*src.values())
    offset = np.load(TREE / "offset-calibration-fidx.npy")
    targets = np.union1d(current, offset)
    net = json.loads((SCALED / "protocol.json").read_text())
    with np.load(GLOBAL) as z:
        full = z["roster"]
        pilot = full[z["pilot"]]
        prob = z["prob"]
    assert len(full) == 630241 and digest(full) == net["global_panel_sha256"]
    assert len(current) == 2 * SIZE and len(targets) == len(current) + len(offset)
    assert (
        np.isin(targets, full).all()
        and not np.isin(uid[full], eval_users[eval_users > 0]).any()
    )
    assert ts[full].max() < min(
        read_feeds(s)["timestamp"].min() for s in ("val", "test")
    )
    fp = {a: digest(x) for a, x in src.items()}
    assert fp == net["source_fidx_sha256"]
    assert all(
        np.isin(np.load(TREE / f"{a}-fidx.npy"), ids).all() for a, ids in src.items()
    )
    scope = np.unique(np.r_[eval_users, uid[targets]])
    scope = scope[scope > 0]
    old = np.load(FORMER / "donors-fidx.npy")
    ok = ~np.isin(uid[old], scope) & ~np.isin(old, targets)
    fixed, banned = old[ok], old[~ok]
    candidates = full[
        ~np.isin(uid[full], scope)
        & ~np.isin(full, np.r_[targets, old])
        & ~np.isin(uid[full], uid[fixed][uid[fixed] > 0])
    ]
    candidates = candidates[np.lexsort((candidates, ts[candidates]))]
    known = candidates[uid[candidates] > 0]
    _, first = np.unique(uid[known], return_index=True)
    candidates = np.sort(np.r_[known[first], candidates[uid[candidates] <= 0]])
    # Match the removed source snapshots on half-day, history length and anonymous status as far as supply permits.
    origin = ts[full].min()

    def cell(x):
        return (
            (uid[x] > 0).astype("i8") * 64 + (ts[x] - origin) // 43200
        ) * 16 + np.digitize(h[x], [1, 8, 16, 32, 64, 96, 128, 160, 192, 224, 255])

    co, cn = cell(banned), cell(candidates)
    rg = np.random.default_rng(512881)
    choose = []
    for key in np.unique(co):
        avail = candidates[cn == key]
        n = int((co == key).sum())
        choose.extend(rg.choice(avail, min(len(avail), n), replace=False))
    nmiss = len(banned) - len(choose)
    if nmiss:
        remaining = np.setdiff1d(candidates, choose)
        choose.extend(rg.choice(remaining, nmiss, replace=False))
    new = np.r_[fixed, np.asarray(choose, dtype=old.dtype)]
    new = new[np.lexsort((new, ts[new]))]
    assert (
        len(np.unique(new)) == SIZE
        and len(np.unique(uid[new][uid[new] > 0])) == (uid[new] > 0).sum()
    )
    assert np.intersect1d(new, targets).size == 0 and not np.isin(uid[new], scope).any()
    active = np.unique(np.r_[new, targets, pilot])
    assert np.isin(active, full).all()
    comparison = np.union1d(old, active)
    with np.load(STORE / "train/roster.npz") as prev:
        cache_union = np.union1d(comparison, prev["ids"])
    assert np.isin(cache_union, full).all() and len(cache_union) <= len(full)
    write_array(OUT / "donors-fidx.npy", new)
    np.savez(
        OUT / "matrix-panel.npz",
        roster=full,
        prob=prob,
        **{a: np.searchsorted(full, ids) for a, ids in src.items()},
    )
    rep = dict(
        supervised_unique=len(targets),
        source_rows=2 * SIZE,
        source_feeds_per_arm=SIZE,
        offset_feeds=len(offset),
        offset_sha256=digest(offset),
        policy_feeds=len(pilot),
        global_sha256=digest(full),
        arm_sha256=fp,
        old_donors=len(old),
        old_donor_fidx_also_supervised=int(np.isin(old, targets).sum()),
        old_donors_with_known_supervised_buyers=int(np.isin(uid[old], scope).sum()),
        retained=len(fixed),
        replaced=len(banned),
        new_known_donors=int((uid[new] > 0).sum()),
        new_anon_donors=int((uid[new] <= 0).sum()),
        replacement_matching_fallback=nmiss,
        donors_sha256=digest(new),
        new_donor_intersection_supervised=0,
        new_known_donor_buyer_intersection_supervised_or_eval=0,
        active_union=len(active),
        active_sha256=digest(active),
        full_union_for_comparison=len(comparison),
        full_comparison_plus_prior_source_preextract=len(cache_union),
        source_budget=len(full),
        feature_cutoff="strict pre-request time, different known buyer; input logs limited to global-panel",
    )
    for p in (OUT / "panel.json", Path(__file__).with_name("panel.json")):
        json_out(p, rep)
    print(rep, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    make()
    if not (OUT / "raw/train/info.json").exists():
        raw.run(OUT, arms())
