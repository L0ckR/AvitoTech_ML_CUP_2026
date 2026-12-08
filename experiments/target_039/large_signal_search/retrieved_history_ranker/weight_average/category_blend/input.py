"""Verified score components, original categories and candidate order for category blending."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from .. import collect, evaluate as swa, forecast
from ... import evaluate as ev, seed_pool
from ...transfer_audit import chronological
from ....sequential_transducer.stage import inventory


ISSUED_SHA = "cba3ea669166abdb8fd8b4c226e96dd83cfe4ebbbb791c9058bc023f31a570f8"
TEMPLATE_SHA = "7837aabc8084c244c30c3da6ed28fdd666fda5ea6ae19075c00bb4204de7b53c"
FORECAST_SHA = {
    "val": "2d1ec5e4aca081a7c8e3ee1303ac184246b456fbc96905a694443521aa243872",
    "test": "1b690373bef40f51733d32ee3ae78f32326f4bbf39d111adf07228e8f0454fc3",
}
# Independent replays of transport.issued512 and issued512_compare.frozen_mix on
# their respective ordered keys, including the different frozen parent on calibration.
HALF_SCORE_SHA = {
    "val": "fd9cbc716db87018d9a684474b7dba8960d8fbd64ef145b34c57eceab21388a8",
    "cal": "bf4ff4834029a302d991a3bc3521fc3f4df4356523fb066fafe2e984dc62bf40",
}


def read(path):
    return json.loads(path.read_text())


def issued_half(parent, graph, off):
    """Apply the issued outer half-blend to the two raw component scores."""
    return ev.mixture(parent, graph, ev.standardized(parent, off), ev.standardized(graph, off), .5)


def checked_half(split, parent, graph, off):
    result = issued_half(parent, graph, off)
    if hashlib.sha256(result.astype("<f4", copy=False)).hexdigest() != HALF_SCORE_SHA[split]:
        raise ValueError(f"The reconstructed {split} scores differ from the verified baseline")
    return result


def release_receipts():
    card = read(collect.HERE / "progress-512.json")
    proof = read(collect.HERE / "mean512-test-verified.json")["files_sha256"]
    transport = read(collect.HERE / "transport/issued512.json")
    if not (
        card["end"] == 512 and card["selected"] == "mean" and card["weight"] == .5
        and transport["issued_sha"] == card["release"]["sha256"] == proof["submission"] == ISSUED_SHA
        and transport["parent_sha"] == card["release"]["parent_sha256"] == proof["public_kernel"] == ev.PARENT_SHA
        and transport["template_sha"] == card["release"]["sample_sha256"] == proof["template"] == TEMPLATE_SHA
        and card["validation_sha"] == proof["val"] == FORECAST_SHA["val"]
        and card["test_forecast_sha"] == proof["test"] == FORECAST_SHA["test"]
        and card["release"]["model_sha256"] == proof["raw_seed_pool"]
    ):
        raise ValueError("The issued SWA512 release or transport receipt has changed")
    return card, proof


def graph_score(split, keys, off):
    path = forecast.forecast_path(split, 512)
    manifest = read(path.with_suffix(".json"))
    if not (ev.sha(path) == manifest["sha256"] == FORECAST_SHA[split]
            and manifest["config"]["window_end"] == 512 and manifest["config"]["split"] == split):
        raise ValueError("The seed forecast differs from the verified release")
    cols = ("mean42", "mean666")
    table = pl.read_parquet(path, columns=[*ev.KEY, *cols])
    if not table.select(ev.KEY).equals(keys):
        raise ValueError("Seed scores do not cover the canonical candidate keys in order")
    scores = {k:table[k].to_numpy() for k in cols}
    if any(x.dtype != np.float32 or not np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Invalid graph seed scores")
    # raw_model rounds the seed pool to float32 before the outer standardization.
    return swa.raw_model(scores, "mean", "pool", off)


def categories(split, keys):
    # Select just the official list-valued item and category columns, also on test.
    parts = list(inventory(split).values())
    table = pl.read_parquet(parts, columns=[*ev.KEY, "category_id"]).explode(["item_id", "category_id"]).sort(ev.KEY)
    if not table.select(ev.KEY).equals(keys) or table["category_id"].null_count():
        raise ValueError("Category rows do not cover the exact candidate keys")
    result = table["category_id"].to_numpy()
    if result.dtype != np.int8 or not np.array_equal(np.unique(result), np.arange(2, 54)):
        raise ValueError("Unexpected native category IDs")
    return result


def early_fit(data):
    if ev.sha(chronological.SCORES) != read(chronological.SURROGATE)["array_file_sha256"]:
        raise ValueError("The archived inner training roster changed")
    with np.load(chronological.SCORES, allow_pickle=False) as archive:
        rows = archive["rows"]
        np.testing.assert_array_equal(data["f"][rows], archive["feed_id"])
        np.testing.assert_array_equal(data["i"][rows], archive["item_id"])
        fit_ids = np.unique(archive["feed_id"][archive["row_fold"] >= 0])
    feed = data["f"][data["off"][:-1]]
    fit = np.isin(feed, fit_ids)
    later = data["cal"] | data["early"] | data["late"]
    ts = data["t"][data["off"][:-1]]
    if len(fit_ids) != 3769 or fit.sum() != 3769 or np.any(fit & later) or ts[fit].max() >= ts[later].min():
        raise ValueError("The 3,769 earlier feeds and later fixed waves overlap")
    with np.load(ev.kernel.VAL, allow_pickle=False) as axis:
        np.testing.assert_array_equal(feed, axis["feed"])
        users = axis["uid"]
        if np.intersect1d(users[fit & (users > 0)], users[later & (users > 0)]).size:
            raise ValueError("A known inner-fit buyer appears in a later wave")
    return fit


def load_val():
    """Return full released-parent validation inputs and whole-feed fit/cal/early/late masks."""
    release_receipts()
    if ev.sha(ev.DATA) != ev.DATA_SHA:
        raise ValueError("Official validation inputs changed")
    with np.load(ev.DATA, allow_pickle=False) as packed:
        d = {k:packed[k] for k in ("f", "i", "y", "b", "t", "off", *ev.GROUPS)}
    ev.validate_groups(d)
    d["fit"] = early_fit(d)
    keys = pl.DataFrame(dict(zip(ev.KEY, (d["f"], d["i"]), strict=True)))
    parent = ev.parent_validation(d, read(ev.kernel.HERE / "submission.json"))
    graph = graph_score("val", keys, d["off"])
    return d, parent, graph, checked_half("val", parent, graph, d["off"]), categories("val", keys)


def load_cal():
    """Use only the 2,524 held calibration feeds and their strictly chronological refit parent."""
    release_receipts()
    cal_keys, y, cal_off, parents = chronological.calibration_data()
    keys, off = seed_pool.canonical("val")
    with np.load(ev.DATA, allow_pickle=False) as saved:
        take = np.repeat(saved["cal"], np.diff(off))
        ts = saved["t"][take]
    if not keys.filter(pl.Series(take)).equals(cal_keys) or len(cal_off) != 2525:
        raise ValueError("Chronological predictions differ from the held calibration roster")
    parent = parents["chronological_refit"]
    if parent.dtype != np.float32 or not np.isfinite(parent).all() or len(parent) != len(cal_keys):
        raise ValueError("Invalid archived chronological parent scores")
    graph = graph_score("val", keys, off)[take]
    cat = categories("val", keys)[take]
    d = dict(f=cal_keys["feed_id"].to_numpy(), i=cal_keys["item_id"].to_numpy(), y=y, t=ts,
             off=cal_off, fit_train_feeds=3769)
    return d, parent, graph, checked_half("cal", parent, graph, cal_off), cat


def load_test():
    """Return canonical inputs with predictions[d['template_order']] in original sample order."""
    release, proof = release_receipts()
    card = read(ev.kernel.HERE / "submission.json")
    parent_path = ev.kernel.HERE / card["file"]
    issued_path = Path(release["release"]["path"])
    if not (ev.sha(parent_path) == card["sha256"] == ev.PARENT_SHA and ev.sha(issued_path) == ISSUED_SHA
            and ev.sha(ev.TEMPLATE) == card["template_sha256"] == TEMPLATE_SHA):
        raise ValueError("Public parent, released SWA512 or official sample changed")
    sample = pl.read_parquet(ev.TEMPLATE)
    if sample.schema != pl.Schema({"feed_id":pl.Int32, "item_id":pl.Int32, "score":pl.Float32}):
        raise ValueError("Unexpected sample schema")
    sample_keys = sample.select(ev.KEY)
    if sample_keys.null_count().to_numpy().any() or sample_keys.is_duplicated().any():
        raise ValueError("Invalid sample keys")
    ordered = sample_keys.with_row_index("sample_row").sort(ev.KEY)
    keys = ordered.select(ev.KEY)
    canon_rows = ordered["sample_row"].to_numpy()
    template_order = np.empty(len(keys), dtype=np.int32)
    template_order[canon_rows] = np.arange(len(keys), dtype=np.int32)
    f, i = (keys[k].to_numpy() for k in ev.KEY)
    off = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1, len(f)]
    if len(f) != 2_904_806 or len(off) != 28_596:
        raise ValueError("Wrong official test dimensions")
    np.testing.assert_array_equal(f[template_order], sample_keys["feed_id"].to_numpy())
    np.testing.assert_array_equal(i[template_order], sample_keys["item_id"].to_numpy())

    def submitted_scores(path):
        table = pl.read_parquet(path)
        if table.schema != sample.schema or not table.select(ev.KEY).equals(sample_keys):
            raise ValueError(f"Output differs from official submission ordering or schema: {path}")
        values = table["score"].to_numpy()[canon_rows]
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite submission scores at {path}")
        return values

    parent, issued = (submitted_scores(path) for path in (parent_path, issued_path))
    graph = graph_score("test", keys, off)
    raw_pool = collect.WORK / "window-mean-pool-512-test.parquet"
    if ev.sha(raw_pool) != proof["raw_seed_pool"]:
        raise ValueError("The archived inner seed pool changed")
    np.testing.assert_array_equal(graph.view("u4"), ev.keyed_scores(raw_pool, keys).view("u4"))
    np.testing.assert_array_equal(issued_half(parent, graph, off).view("u4"), issued.view("u4"))
    d = dict(f=f, i=i, off=off, template_order=template_order)
    return d, parent, graph, issued, categories("test", keys)
