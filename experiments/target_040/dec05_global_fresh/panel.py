"""Draw new target-like source feeds unseen by every member of the earlier global ensemble."""

import json
from pathlib import Path

import numpy as np
from avito_ranker.data.flatten import read_feeds

from ..dec04_native.panel import CELL
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_e125.scale import allocate
from ..dec05_global_native.panel import ARMS, HISTORY64, NATIVE, PANEL_SHA
from ..fdx_pilot.train import write_array

OUT = NATIVE.parent / "dec05_global_fresh"
SIZE = 131072
SEED = 612251


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    old = json.loads((NATIVE.parent / "dec05_global_native/panel.json").read_bytes())
    raw = read_feeds("train")
    val, test = (read_feeds(s) for s in ("val", "test"))
    users = raw["user_id"].to_numpy()
    ts = raw["timestamp"].to_numpy()
    with np.load(NATIVE / "global-panel.npz") as p:
        roster = p["roster"]
        pilot = roster[p["pilot"]]
        prob = p["prob"]
        source = np.union1d(*[roster[p[a]] for a in ARMS])
    if digest(roster) != PANEL_SHA or len(roster) != 630241:
        raise ValueError("Wrong source roster")
    donors = np.load(HISTORY64 / "donors-fidx.npy")
    offset = np.load(NATIVE.parent / "dec05_global_panel/offset-calibration-fidx.npy")
    used = np.unique(np.r_[source, donors, pilot, offset])
    if (
        len(used) != old["ensemble_union"]
        or digest(used) != old["ensemble_union_sha256"]
    ):
        raise ValueError("Global parent union mismatch")
    banned = np.unique(
        np.r_[users[used], val["user_id"].to_numpy(), test["user_id"].to_numpy()]
    )
    banned = banned[banned > 0]
    eligible = ~np.isin(roster, used) & ~np.isin(users[roster], banned)
    ix = np.flatnonzero(eligible)
    if len(ix) < SIZE:
        raise ValueError(f"Only {len(ix)} fresh buyers' feeds available")

    def strata(tab):
        return (
            4 * np.digitize(tab["M"].to_numpy(), CELL)
            + (tab["timestamp"].to_numpy().astype("i8") // 21600) % 4
        )

    group = strata(raw)[roster]
    expected = np.bincount(strata(test), minlength=4 * (len(CELL) + 1))
    available = np.bincount(group[ix], minlength=len(expected))
    allocations = allocate(expected, available, SIZE)
    rng = np.random.default_rng(SEED)
    parts = []
    for k, target in enumerate(allocations):
        if not target:
            continue
        pool = ix[group[ix] == k]
        weight = 0.10 + prob[pool].astype("f8") ** 2
        parts.append(
            rng.choice(pool, int(target), replace=False, p=weight / weight.sum())
        )
    rows = np.sort(np.concatenate(parts))
    ids = roster[rows]
    union = np.union1d(ids, used)
    if (
        len(np.unique(ids)) != SIZE
        or len(union) != old["ensemble_union"] + SIZE
        or len(union) * 5 > len(raw)
        or np.any(np.isin(users[ids], banned))
        or ts[ids].max() >= val["timestamp"].min()
    ):
        raise ValueError("Eligibility or budget error")
    p = OUT / "panel.json"
    rec = {
        "n": SIZE,
        "eligible": len(ix),
        "mean_p": float(prob[rows].mean()),
        "eligible_mean_p": float(prob[ix].mean()),
        "median_length": int(np.median(raw["M"].to_numpy()[ids])),
        "source_candidates": int(raw["M"].to_numpy()[ids].sum()),
        "known_buyers": len(np.unique(users[ids][users[ids] > 0])),
        "anonymous_feeds": int((users[ids] <= 0).sum()),
        "seed": SEED,
        "raw_count": len(raw),
        "old_union": len(used),
        "old_union_sha256": digest(used),
        "union": len(union),
        "union_fraction": len(union) / len(raw),
        "union_sha256": digest(union),
        "global_roster_sha256": digest(roster),
        "source_fidx_sha256": digest(ids),
        "source_prob_sha256": digest(prob[rows]),
        "selection_observed_labels": 0,
        "known_buyer_overlap_old_eval": 0,
        "feed_overlap_previous": 0,
        "length_bin_edges": CELL.tolist(),
        "test_counts_by_length_and_sixhour_utc": expected.tolist(),
        "available_by_stratum": available.tolist(),
        "selected_by_stratum": allocations.tolist(),
        "selection": "Allocate in proportion to test length × six-hour UTC histograms, capping at available supply. Sample in each cell with weights .10 + p(random)^2. Only test impression metadata was used.",
        "frozen_teachers": "1/4 of each within-feed standardized global FDX 160k SWA(3,4,5) and E125 96k source epoch4; random-order inference for FDX. No teacher trained on the feed or on any known buyer in this source.",
        "paired_fit": "Both FDX fresh initialization seed 6731, width 192, 20 ctx columns and identical five-epoch schedule. Control click and production-order supervision; student replaces half its click objective with soft-label CE on the model's random-order view, preserving the order objective.",
        "release": "Half frozen existing global FDX/E125/tree ensemble and half fresh SWA(3,4,5). Compare student and click control using identical weights. Select among unchanged, control and student on 2052 clean early feeds; also publish a separate fixed student file.",
    }
    if p.exists() and json.loads(p.read_bytes()) != rec:
        raise ValueError("Existing experiment panel changed")
    write_array(OUT / "source-fidx.npy", ids)
    write_array(OUT / "source-prob.npy", prob[rows])
    json_out(p, rec)
    json_out(Path(__file__).with_name("panel.json"), rec)
    print(
        {
            k: rec[k]
            for k in (
                "n",
                "eligible",
                "source_candidates",
                "union",
                "union_fraction",
                "source_fidx_sha256",
                "mean_p",
            )
        },
        flush=True,
    )


if __name__ == "__main__":
    run()
