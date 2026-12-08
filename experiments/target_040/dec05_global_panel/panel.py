"""Choose nested, matched source arms from the independent globally screened 20% manifest."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.data.flatten import read_feeds
from ..dec04_exposure import fit
from ..dec05_e125_packed.panel import digest, json_out
from ..fdx_pilot.train import write_array

OUT = fit.OUT.parent / "dec05_global_panel"
STORE = fit.OUT / "global-panel"
GLOBAL = OUT.parent / "dec04_native/global-panel.npz"
ARMS = ("uniform", "adapted")
SEED = 512806


def quota(count, total):
    raw = count.astype("f8") * total / count.sum()
    result = np.floor(raw).astype("i8")
    n = total - result.sum()
    result[np.argsort(-(raw - result), kind="stable")[:n]] += 1
    assert np.all(result <= count)
    return result


def make():
    OUT.mkdir(exist_ok=True)
    metadata = json.loads(GLOBAL.with_suffix(".json").read_text())
    with np.load(GLOBAL) as z:
        full = z["roster"]
        pilot = full[z["pilot"]]
        allp = z["prob"]
        arm_pool = {k: full[z[k]] for k in ARMS}
    assert len(full) == 630241 and len(pilot) == 32768 and np.all(np.diff(full) > 0)
    assert (
        digest(full.astype("<i8")) == metadata["roster_sha256"]
        and metadata["supervised_clicks_used_for_screen"] == 0
    )
    with np.load(STORE / "train/roster.npz") as z:
        ids = z["ids"]
        masks = {k: z[k] for k in ARMS}
        pr = z["p"]
        starts = z["starts"]
    tab = read_feeds("train")
    times = tab["timestamp"].to_numpy()
    sizes = tab["M"].to_numpy()
    uid = tab["user_id"].to_numpy()
    banned = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    banned = banned[banned > 0]
    assert not np.isin(uid[full], banned).any()
    assert times[full].max() < read_feeds("val")["timestamp"].min()
    index = np.searchsorted(full, ids)
    np.testing.assert_array_equal(full[index], ids)
    np.testing.assert_array_equal(allp[index], pr)
    np.testing.assert_array_equal(np.diff(starts), sizes[ids])
    for arm in ARMS:
        assert np.isin(ids[masks[arm]], arm_pool[arm]).all()
    # Joint time and size stratification. Counts in every nonempty matched cell are identical.
    size = sizes[ids]
    ts = times[ids]
    t0 = int(times[full].min())
    cells = size // 8 * 32 + (ts - t0) // (12 * 3600)
    assert ((ts - t0) // (12 * 3600)).max() < 32
    common = masks["adapted"] & masks["uniform"]
    pools = {k: np.flatnonzero(masks[k] & ~common) for k in ARMS}
    count = np.minimum(
        *[np.bincount(cells[x], minlength=int(cells.max() + 1)) for x in pools.values()]
    )
    assert count.sum() >= 16384
    rg = np.random.default_rng(SEED)
    q = quota(count, 16384)
    q8 = quota(q, 8192)
    balanced = q // 2
    odd_cells = np.flatnonzero(q % 2)
    balanced[odd_cells[::2]] += 1
    assert balanced.sum() == 8192
    selected = {}
    rec = {}
    for arm, pool in pools.items():
        parts = [
            rg.choice(pool[cells[pool] == c], int(q[c]), replace=False)
            for c in np.flatnonzero(q)
        ]
        rel = np.sort(np.concatenate(parts))
        half = np.sort(
            np.concatenate([g[: q8[c]] for c, g in zip(np.flatnonzero(q), parts)])
        )
        balanced_half = np.sort(
            np.concatenate([g[: balanced[c]] for c, g in zip(np.flatnonzero(q), parts)])
        )
        selected[arm] = rel
        for tag, pick in (("", rel), ("-8k", half), ("-8k-balanced", balanced_half)):
            write_array(OUT / f"{arm}{tag}-fidx.npy", ids[pick])
            rec[arm + tag] = dict(
                feeds=len(pick),
                rows=int(size[pick].sum()),
                fidx_sha256=digest(ids[pick].astype("<i8")),
                mean_p=float(pr[pick].mean()),
                high_p=float((pr[pick] >= 0.8).mean()),
                mean_size=float(size[pick].mean()),
                mean_timestamp=float(ts[pick].mean()),
                min_ts=int(ts[pick].min()),
                max_ts=int(ts[pick].max()),
                strata_sha256=digest(np.bincount(cells[pick], minlength=len(count))),
            )
    a, b = selected.values()
    assert not np.intersect1d(a, b).size
    remaining = np.setdiff1d(np.flatnonzero(pr >= 0.8), np.r_[a, b])
    cal = np.sort(rg.choice(remaining, 4096, replace=False))
    write_array(OUT / "offset-calibration-fidx.npy", ids[cal])
    supervised = np.unique(ids[np.r_[a, b, cal]])
    exposures = np.union1d(supervised, pilot)
    examined = np.union1d(ids, pilot)
    assert len(exposures) <= len(full) and np.isin(examined, full).all()
    report = dict(
        global_manifest=str(GLOBAL),
        global_roster=len(full),
        global_sha256=metadata["roster_sha256"],
        policy_fit=len(pilot),
        unlabeled_screen_rows=len(tab),
        policy_fit_sha256=digest(pilot.astype("<i8")),
        policy_used_clicks=False,
        source_matrix_rows=int(starts[-1]),
        source_matrix_feeds=len(ids),
        cache_union_plus_policy=len(examined),
        old_arms={k: int(masks[k].sum()) for k in ARMS},
        old_arm_overlap=int(common.sum()),
        seed=SEED,
        eligibility="Known val/test buyers excluded from the entire global roster; every source timestamp strictly precedes first official val.",
        feature_origin="Only current request numeric values, categories, histories, embeddings and their within-slate context.",
        matching="Eight-candidate bins crossed with half-day intervals. Both arms have identical counts by cell. Each 8192 is nested in its own 16384 panel.",
        eligible_matched_counts=int(count.sum()),
        strata=int((q > 0).sum()),
        arms=rec,
        offset_calibration=len(cal),
        offset_fidx_sha256=digest(ids[cal].astype("<i8")),
        distinct_supervised=len(supervised),
        distinct_supervised_plus_policy=len(exposures),
        known_val_test_buyer_overlap=0,
    )
    for path in (OUT / "panel.json", Path(__file__).with_name("panel.json")):
        json_out(path, report)
    print(report, flush=True)


if __name__ == "__main__":
    make()
