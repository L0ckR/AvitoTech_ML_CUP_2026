"""Publish the 160k density arm with the native train panel's relative indexing."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from ..fdx_pilot import blend
from .sample import BUDGET, DETECTOR, OUT, RANDOM_SEED, fit, fp

COUNT = 160000
NAME = "panel-density160"


def build():
    with np.load(DETECTOR) as f:
        base = dict(f)
    with np.load(OUT/"density.npz") as f:
        ids = f["ids"]
        ratio = f["ratio"]
    with np.load(OUT/"arms.npz") as f:
        pilot = f["density"]
    assert np.array_equal(base["roster"][np.searchsorted(base["roster"],ids)],ids)
    rank = np.random.default_rng(RANDOM_SEED).exponential(size=len(ids)) / np.clip(ratio,.05,20)
    pick = lambda n: np.sort(ids[np.argpartition(rank,n-1)[:n]])
    selected = pick(COUNT)
    np.testing.assert_array_equal(pick(BUDGET),pilot)
    sel = np.searchsorted(base["roster"],selected)
    assert np.array_equal(base["roster"][sel],selected) and len(np.unique(selected))==COUNT
    tr = pl.read_parquet(fit.FLAT/"train/feeds.parquet",columns=["user_id","M"])
    eval_users = np.unique(np.concatenate([pl.read_parquet(fit.FLAT/s/"feeds.parquet",columns=["user_id"])["user_id"].to_numpy()
                                           for s in ("val","test")]))
    forbidden_selected = int(np.isin(tr["user_id"].to_numpy()[selected],eval_users[eval_users>0]).sum())
    assert forbidden_selected == 0
    payload = dict(roster=base["roster"], uniform=base["uniform"], adapted=sel, joint=np.union1d(base["uniform"],sel),
                   prob=base["prob"])
    panel = DETECTOR.parent/(NAME+".npz")
    temp = panel.with_suffix(".pending.npz")
    np.savez(temp,**payload)
    temp.replace(panel)
    with np.load(panel) as f:
        assert np.array_equal(f["roster"][f["adapted"]],selected) and np.array_equal(f["prob"],base["prob"])
    np.save(OUT/"density160-absolute-fidx.npy",selected)
    x = np.searchsorted(ids,selected)
    receipt = dict(panel=str(panel),sha256=blend.sha256(panel),roster_count=len(base["roster"]),roster_sha256=fp(base["roster"]),
                   eligible_count=len(ids),eligible_sha256=fp(ids),selected_count=COUNT,selected_absolute_fidx_sha256=fp(selected),
                   selected_relative_index_sha256=fp(sel),source_density_sha256=blend.sha256(OUT/"density.npz"),
                   density_method="out-of-buyer-fold test/train density ratio, three folds, no times/IDs/positions/targets",
                   selector="NumPy default_rng(seed).exponential(size=eligible_count)/clip(ratio,0.05,20); smallest 160000 priorities",
                   seed=RANDOM_SEED,avg_ratio=float(ratio[x].mean()),avg_prandom=float(base["prob"][sel].mean()),
                   avg_size=float(tr["M"].to_numpy()[selected].mean()),pilot_inside=int(np.isin(pilot,selected).sum()),
                   pilot_count=BUDGET,pilot_sha256=fp(pilot),known_val_test_buyer_overlap_feeds=forbidden_selected,
                   absolute_ids_file=str(OUT/"density160-absolute-fidx.npy"),
                   index_convention="roster: absolute fidx; uniform/adapted/joint: positions in roster; prob: original bounded exploration propensity")
    for path in (OUT/(NAME+".json"), DETECTOR.parent/(NAME+".json"), Path(__file__).parent/(NAME+".json")):
        path.write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2),flush=True)


if __name__=="__main__":
    build()
