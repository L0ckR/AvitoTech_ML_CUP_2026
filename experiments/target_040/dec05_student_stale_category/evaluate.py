"""Preserve original scores inside each category while transporting stale-category softmax mass."""

from pathlib import Path
import json
import numpy as np
from avito_ranker.data.flatten import read_flat
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_fdx_audit.segments import groups, SRC
from ..dec05_native_quant_profile.features import OUT as PROFILE
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_expand.checkpoint import DEST, STUDENT
from ..dec05_student_views.evaluate import ANCHOR
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .infer import OUT, TREATMENTS

LIMIT = 256
CATS = 64


def nearest(s, t):
    n = t["M"].to_numpy()
    off = t["cand_off"].to_numpy()
    np.testing.assert_array_equal(off, n.cumsum() - n)
    hs = t["hist_off"].to_numpy()
    h = t["H"].to_numpy()
    g = np.repeat(np.arange(len(n)), n)
    cc = read_flat(s, "cand_category_id").astype("i8")
    hc = read_flat(s, "hist_category_id")
    assert (
        cc.min() >= 0
        and cc.max() < CATS
        and h.max() <= LIMIT
        and hc.min() >= 0
        and hc.max() < CATS
    )
    first = np.full((len(n), CATS), 1000000, "i4")
    for f in range(len(n)):
        vals, idx = np.unique(hc[hs[f] : hs[f] + min(h[f], LIMIT)], return_index=True)
        first[f, vals] = idx
    return n, g, cc, g * CATS + cc, first[g, cc]


def logmass(v, n, g, cell):
    off = n.cumsum() - n
    ex = np.exp(v.astype("f8") - np.maximum.reduceat(v, off)[g])
    ex /= np.add.reduceat(ex, off)[g]
    q = np.bincount(cell, weights=ex, minlength=len(n) * CATS).reshape(len(n), CATS)
    np.testing.assert_allclose(q.sum(1), 1.0, atol=2e-12, rtol=0)
    return np.log(np.maximum(q.ravel()[cell], 1e-300))


def assemble(stored, log, n, g, depth, cell):
    out = {"raw": stored}
    blocks = {
        "8_31": (depth >= 8) & (depth < 32),
        "32plus": (depth >= 32) & (depth < LIMIT),
    }
    reps = {}
    for prefix in ("skip", "trim"):
        delta = np.zeros(len(depth), "f8")
        for k, b in ((8, "8_31"), (32, "32plus")):
            m = blocks[b]
            local = 0.5 * (log[prefix + str(k)] - log["raw"])
            delta[m] = local[m]
            stats = local[m]
            reps[prefix + str(k)] = dict(
                rows=int(m.sum()),
                feeds=int(np.unique(g[m]).size),
                feed_category_cells=int(np.unique(cell[m]).size),
                half_logmass_delta_q05_mean_q95=[
                    float(np.quantile(stats, 0.05)),
                    float(stats.mean()),
                    float(np.quantile(stats, 0.95)),
                ],
            )
        valid = blocks["8_31"] | blocks["32plus"]
        assert np.all(delta[~valid] == 0)
        # One float64 delta per original category; sort test catches any item-specific leakage.
        order = np.argsort(cell, kind="stable")
        assert np.all(np.diff(delta[order])[np.diff(cell[order]) == 0] == 0)
        out[prefix] = (stored.astype("f8") + delta).astype("f4")
        np.testing.assert_array_equal(out[prefix][~valid], stored[~valid])
    return out, blocks, reps


def masks_for_validation(t, y, n, depth):
    band = np.select([depth < 8, depth < 32, depth < LIMIT], [0, 1, 2], default=3)
    off = n.cumsum() - n
    lo = np.minimum.reduceat(np.where(y > 0, band, 4), off)
    hi = np.maximum.reduceat(np.where(y > 0, band, -1), off)
    assert np.all(lo <= hi)
    ref, matched = groups(t, y)
    assert matched.sum() == 14306
    oracle = ref["pos cat novelty [L]"]
    for i, tag in enumerate(("last8", "h8-31", "h>=32", "never")):
        np.testing.assert_array_equal(oracle == tag, lo == i)
    return {
        "published_8_31": matched & (lo == 1),
        "published_32plus": matched & (lo == 2),
        "pure_8_31": (lo == 1) & (hi == 1),
        "pure_32plus": (lo == 2) & (hi == 2),
        "pure_recent": (lo == 0) & (hi == 0),
        "pure_never": (lo == 3) & (hi == 3),
        "matched": matched,
    }


def run(val_only=False):
    receipt_name = "validation.json" if val_only else "results.json"
    if (OUT / receipt_name).exists():
        return
    v, g, lab, t, keys, waves, early = split_data()
    y = lab["target"].to_numpy()
    u = v["user_id"].to_numpy()
    f = v["feed_id"].to_numpy()
    ref = json.loads((DEST / "results.json").read_text())
    val_receipt = json.loads((OUT / "val-infer.json").read_text())
    receipt = (
        {"splits": {"val": val_receipt}}
        if val_only
        else json.loads((OUT / "inference.json").read_text())
    )
    rep = dict(
        inference=receipt,
        mass_share=0.5,
        transfer_share=0.125,
        comparison_csv_sha256=blend.sha256(SRC / "segments_G3.csv"),
        source_a5=ref["selection"],
        coverage={},
        standalone={},
        fixed={},
        paired={},
        submission={},
    )
    data = [("val", v)] if val_only else [("val", v), ("test", t)]
    if not val_only and (OUT / "validation.json").exists():
        rep = json.loads((OUT / "validation.json").read_text())
        assert rep["inference"]["splits"]["val"] == receipt["splits"]["val"]
        rep["inference"] = receipt
        data = [("test", t)]
    for s, tab in data:
        n, group, cat, cell, depth = nearest(s, tab)
        if s == "val":
            np.testing.assert_array_equal(group, g)
        stored = np.load(STUDENT / f"source-{s}.npy")
        raw = {k: np.load(OUT / f"{k}-{s}.npy") for k, _ in TREATMENTS}
        lmass = {k: logmass(a, n, group, cell) for k, a in raw.items()}
        outputs, block, rep["coverage"][s] = assemble(
            stored, lmass, n, group, depth, cell
        )
        for k in ("skip", "trim"):
            write_array(OUT / f"student-{k}-{s}.npy", outputs[k])
        # These two pre-existing arrays are cross-checked against the published metrics and template SHA.
        native = zscore(np.load(PROFILE / f"native-{s}.npy"), n)
        tree = zscore(np.load(PROFILE / f"baseline-{s}.npy"), n) - native
        origin = zscore(stored, n)
        if s == "val":
            buckets = masks_for_validation(tab, y, n, depth)
            off = n.cumsum() - n
            clicks = np.add.reduceat(y, off)
            nll = {
                k: -np.add.reduceat(y * logmass(a, n, group, cell), off) / clicks
                for k, a in outputs.items()
            }
            rep["positive_category_nll"] = {}
            for wave, sel in (("all", waves["all"]), ("late", waves["late"])):
                local = {}
                for name, sub in (
                    ("all", sel),
                    *(
                        (name, sel & buckets[name])
                        for name in ("pure_8_31", "pure_32plus")
                    ),
                ):
                    delta = nll["skip"][sub] - nll["trim"][sub]
                    local[name] = {
                        **{k: float(vv[sub].mean()) for k, vv in nll.items()},
                        "skip_minus_trim_nll": float(delta.mean()),
                        "cluster_bootstrap_ci95": blend.bootstrap(
                            delta, u[sub], f[sub], 224061
                        ),
                    }
                rep["positive_category_nll"][wave] = local
        for mode in ("oof", "temporal") if s == "val" else ("test",):
            anchor = (
                0.875 * zscore(np.load(ANCHOR / f"{mode}.npy"), n)
                + 0.125 * zscore(origin, n)
                + 0.125 * tree
            )
            pool = {
                k: anchor + 0.125 * (zscore(a, n) - origin) for k, a in outputs.items()
            }
            np.testing.assert_array_equal(pool["raw"], anchor)
            for k in ("skip", "trim"):
                write_array(OUT / f"fixed-{k}-{mode}.npy", pool[k])
            if s == "test":
                for k, arr in (
                    ("standalone", outputs["skip"]),
                    ("fixed", pool["skip"]),
                    ("matched_trim", pool["trim"]),
                ):
                    rep["submission"][k] = blend.serialize_submission(
                        OUT / f"stale-category-{k}.parquet", arr, keys, blend.TEMPLATE
                    )
                checked = OUT / "anchor-check.parquet"
                rep["anchor_sha256"] = blend.serialize_submission(
                    checked, anchor, keys, blend.TEMPLATE
                )["sha256"]
                assert rep["anchor_sha256"] == ref["submission"]["sha256"]
                checked.unlink()
                continue
            wave = waves["all" if mode == "oof" else "late"]
            masks = {"wave": wave, **{k: m & wave for k, m in buckets.items()}}
            if mode == "oof":
                masks["clean_early"] = early
            rep.setdefault("group_counts", {})[mode] = {
                k: int(m.sum()) for k, m in masks.items()
            }
            for level, preds in (("standalone", outputs), ("fixed", pool)):
                per = {}
                for k, a in preds.items():
                    pv = score(n, y, a)
                    per[k] = pv
                    means = {name: float(pv[m].mean()) for name, m in masks.items()}
                    primary = {
                        name: masks[name]
                        for name in ("wave", "pure_8_31", "pure_32plus")
                    }
                    off, signature = scores.official_report(lab, a, v, g, primary)
                    for name, vv in off.items():
                        np.testing.assert_allclose(vv, means[name], rtol=0, atol=2e-10)
                    rep[level].setdefault(mode, {})[k] = means
                    rep["organizer"] = signature
                for a, b in (("skip", "trim"), ("skip", "raw"), ("trim", "raw")):
                    rep["paired"].setdefault(mode, {}).setdefault(level, {})[
                        a + "_minus_" + b
                    ] = {
                        name: blend.pair(per[a][m], per[b][m], u[m], f[m])
                        for name, m in masks.items()
                        if name not in ("matched", "clean_early")
                    }
            np.testing.assert_allclose(
                rep["fixed"][mode]["raw"]["wave"],
                ref[mode]["source"],
                rtol=0,
                atol=2e-10,
            )
    import csv

    with (SRC / "segments_G3.csv").open(newline="") as stream:
        author = {
            r["bucket"]: r
            for r in csv.DictReader(stream)
            if r["seg"] == "pos cat novelty [L]"
        }
    rep["published_comparison"] = {}
    for bucket, label in (("h8-31", "published_8_31"), ("h>=32", "published_32plus")):
        row = author[bucket]
        assert int(row["n"]) == rep["group_counts"]["oof"][label]
        vals = rep["fixed"]["oof"]
        ref_score = float(row["G3"])
        rep["published_comparison"][bucket] = dict(
            feeds=int(row["n"]),
            G3=ref_score,
            original_gap=ref_score - vals["raw"][label],
            skip_gap=ref_score - vals["skip"][label],
            trim_gap=ref_score - vals["trim"][label],
            gain_toward_G3=vals["skip"][label] - vals["raw"][label],
        )
    for p in (
        [OUT / receipt_name]
        if val_only
        else [OUT / receipt_name, Path(__file__).with_name(receipt_name)]
    ):
        json_out(p, rep)
    print(rep["fixed"], rep["submission"], flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-only", action="store_true")
    run(parser.parse_args().val_only)
