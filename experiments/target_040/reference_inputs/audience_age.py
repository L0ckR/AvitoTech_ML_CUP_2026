"""Measure the recent arrival of distinct buyers using only the first observation of each buyer-item pair."""
import argparse
import fcntl
import json
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data import flatten

from neural_prepare import write_json
from .. import validation
from ..donors import DonorIndex
from ..full_graph import pool
from ..swing.measure import ndcg, offsets

OUT = Path(".cache/target040/reference-inputs/audience-age")
WINDOWS = ["last_day", "previous_day", "last_three_days", "previous_three_days", "last_seven_days", "last_arrival_age"]
NAMES = [f"arrival_{role}_{w}" for role in ("history","shown") for w in WINDOWS]
ARMS = ("calendar", "rotated")


@nb.njit(cache=True)
def gather(ids, ptr, post, last_id, span):
    observed = np.zeros((len(ids), 2, 6), np.float32)
    totals = np.zeros(len(ids), np.int32)
    for j, item in enumerate(ids):
        shift = 1 + ((np.int64(item) * 48271 + 77311) % 2147483647) % (span - 1)
        observed[j, 0, 5] = observed[j, 1, 5] = span
        if 0 < item <= last_id:
            start, end = ptr[item], ptr[item + 1]
            totals[j] = end - start
            for i in range(start, end):
                bucket = int(post[i] >> 22)
                if bucket >= span:
                    raise ValueError("A buyer posting falls past the training cutoff")
                for arm in range(2):
                    age = span - 1 - ((bucket + arm * shift) % span)
                    observed[j,arm,0] += age < 4
                    observed[j,arm,1] += 4 <= age < 8
                    observed[j,arm,2] += age < 12
                    observed[j,arm,3] += 12 <= age < 24
                    observed[j,arm,4] += age < 28
                    observed[j,arm,5] = min(observed[j,arm,5], age)
    return totals, observed


def build():
    donors = DonorIndex()
    origin = donors.receipt["origin"]
    if donors.receipt["width_seconds"] != 21600:
        raise ValueError("Six-hour posting intervals are required")
    last = int(flatten.read_feeds("train")["timestamp"].max())
    span = (last - origin) // 21600 + 1
    ids = np.unique(np.concatenate([flatten.read_flat(split,"cand_item_id") for split in ("val","test")]))
    if len(ids) != 3401538:
        raise ValueError("Candidate dictionary differs from the official roster")
    rng = np.random.default_rng(68461)
    checked = rng.choice(len(ids), 2048, replace=False)
    columns = {"item_id":ids}
    summary = {}
    for k,role in enumerate(("history","shown")):
        ptr, post, cap = donors.tables[3*k:3*k+3]
        total, values = gather(ids,ptr,post,cap,span)
        for j in checked:
            item = int(ids[j])
            bins = (post[ptr[item]:ptr[item+1]] >> 22).astype("i4") if 0 < item <= cap else np.empty(0,"i4")
            shift = 1 + ((item*48271 + 77311) % 2147483647) % (span-1)
            if total[j] != len(bins):
                raise ValueError("Incorrect total degree")
            for arm in range(2):
                age = span-1-(bins+arm*shift)%span
                expected = [(age<4).sum(), ((age>=4)&(age<8)).sum(), (age<12).sum(),
                            ((age>=12)&(age<24)).sum(), (age<28).sum(), age.min(initial=span)]
                np.testing.assert_array_equal(values[j,arm], expected)
        columns["total_"+role] = total
        for arm,name in enumerate(ARMS):
            for i,field in enumerate(WINDOWS):
                x = values[:,arm,i]
                columns[f"{name}_arrival_{role}_{field}"] = x/4 if i==5 else np.log1p(x)
        summary[role] = dict(items_seen=int(np.count_nonzero(total)), distinct_buyer_item_pairs=int(total.sum()),
                             latest_day_buyers=int(values[:,0,0].sum(dtype="f8")),
                             items_changed_by_rotation=int(np.any(values[:,0]!=values[:,1],axis=1).sum()))
    dest = OUT / "items.parquet"
    stage = dest.with_suffix(".partial")
    pl.DataFrame(columns).write_parquet(stage)
    stage.replace(dest)
    receipt = dict(graph_sha=donors.signature, sha=pool.digest(dest), bins=span, origin=origin, last_train=last,
                   dictionary=len(ids), verified_items_per_role=len(checked), counts=summary, columns=NAMES,
                   control="Same item-specific circular shift in both roles, all distinct buyers preserved")
    write_json(OUT / "receipt.json", receipt)
    write_json(Path(__file__).with_name("audience-age-source.json"), receipt)
    print(receipt["counts"], flush=True)


def read(arm):
    path = OUT / "items.parquet"
    if pool.digest(path) != json.loads((OUT / "receipt.json").read_text())["sha"]:
        raise ValueError("Arrival table differs from its verified source")
    renamed = {arm+"_"+name:name for name in NAMES}
    return pl.read_parquet(path, columns=["item_id",*renamed]).rename(renamed)


def compare(args):
    dirs = {arm:OUT/f"graph{args.step}-{arm}" for arm in ARMS}
    receipts = {arm:json.loads((root/"analysis.json").read_text()) for arm,root in dirs.items()}
    for field in ("trees","tree_parameters","names","base","base_coef","graph_sha","fit_feeds","fit_rows","age_table_sha"):
        if receipts["calendar"][field] != receipts["rotated"][field]:
            raise ValueError("Tree controls differ outside the arrival calendar")
    frame = validation.read_labels(args.raw).sort(pool.KEYS)
    for arm,root in dirs.items():
        path = root/"arrival-val.parquet"
        if pool.digest(path) != receipts[arm]["arrival_sha"] or receipts[arm]["age_arm"] != arm:
            raise ValueError("Unrecognized fixed-weight arrival forecasts")
        frame = pool.join_exact(frame, path, "score", arm)
    f,y,t = [frame[k].to_numpy() for k in ("feed_id","target","timestamp")]
    starts,_ = offsets(f)
    buyers = flatten.read_feeds("val").select("feed_id","user_id").sort("feed_id")
    if not np.array_equal(buyers["feed_id"].to_numpy(),f[starts]):
        raise ValueError("Unaligned comparison roster")
    u = buyers["user_id"].to_numpy()
    scores = {arm:ndcg(f,y,frame[arm].to_numpy()) for arm in ARMS}
    waves = {}
    for name, mask in (("early",(t[starts]>validation.FIT_END)&(t[starts]<=validation.TUNE_END)),
                       ("late",t[starts]>validation.TUNE_END)):
        if mask.sum()!=validation.EXPECTED[name][0]:
            raise ValueError("Incomplete held wave")
        waves[name] = dict(feeds=int(mask.sum()), ndcg={k:float(v[mask].mean()) for k,v in scores.items()},
                           paired=pool.pair(scores["calendar"][mask], scores["rotated"][mask], u[mask], f[starts][mask]))
    result = dict(step=args.step, waves=waves, sha={k:r["arrival_sha"] for k,r in receipts.items()},
                  comparison="Both 50-tree models added at unit weight to the same r02 and graph scores")
    write_json(Path(__file__).with_name(f"audience-age-graph{args.step}.json"), result)
    print(waves, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("build","compare"))
    p.add_argument("--step", type=int, default=512)
    p.add_argument("--raw", type=Path, default=Path(".cache/target040/raw/competition"))
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / (args.action+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        build() if args.action=="build" else compare(args)
