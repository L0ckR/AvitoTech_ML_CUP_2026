"""Paired organizer scoring of CE and the fixed hybrid on early, forward and all buyer folds."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from avito_ranker.metrics import ndcg_per_feed

from ..dec04_ensemble.mixer import layout
from ..dec04_stack.scores import official_report
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_native_ft.finish import ANCHOR, PREFIX
from ..fdx_pilot import blend, verify
from ..fdx_pilot.train import write_array
from .loss import CE_WEIGHT, PAIR_SCALE
from .train import CE, CHECKPOINT, OUT

ARMS = ("ce", "hybrid")


def audit(c):
    meta, off, n, rows = layout("val")
    f, u = meta["feed_id"].to_numpy(), meta["user_id"].to_numpy()
    keys = np.column_stack([f[rows], np.load(blend.FLAT / "val/cand_item_id.npy")])
    target = verify.validation_frame(
        SimpleNamespace(flat=blend.FLAT, raw=blend.TEMPLATE.parent), meta, rows, keys
    )
    early, late = c["waves"]["early"], c["waves"]["late"]
    clean = early & c["clean"] & ~np.isin(u, u[late & (u > 0)])
    assert clean.sum() == 2052 and late.sum() == 4811
    return (
        meta,
        off,
        n,
        rows,
        keys,
        target,
        target["target"].to_numpy(),
        f,
        u,
        clean,
        early,
        late,
    )


def measure(meta, target, y, f, u, off, n, rows, masks, scores):
    values = {k: ndcg_per_feed(a, y, off, n) for k, a in scores.items()}
    official = {
        k: official_report(target, a, meta, rows, masks)[0] for k, a in scores.items()
    }
    for arm, metrics in official.items():
        np.testing.assert_allclose(
            [values[arm][mask].mean() for mask in masks.values()],
            list(metrics.values()),
            atol=2e-9,
            rtol=0,
        )
    differences = {
        f"{a}_vs_{b}": {
            wave: blend.pair(values[a][mask], values[b][mask], u[mask], f[mask])
            for wave, mask in masks.items()
        }
        for a, b in (
            ("hybrid", "ce"),
            ("selected", "ce"),
            ("strict_plus_increment", "strict"),
        )
    }
    return {"official": official, "paired": differences}


def forward(c, spec):
    meta, off, n, rows, keys, target, y, f, u, clean, early, late = audit(c)
    period = (early | late)[rows]
    paths = {"ce": CE / "forward/val-val.npy", "hybrid": OUT / "forward/hybrid/val.npy"}
    scores = {}
    original = np.load(c["archived_val"])
    for arm, path in paths.items():
        a = np.load(path)
        assert not a[~period].any() and np.isfinite(a).all()
        a[~period] = original[~period]
        scores[arm] = a
        write_array(OUT / f"{arm}-forward.npy", a)
    per = {k: ndcg_per_feed(v, y, off, n) for k, v in scores.items()}

    def choose(mask):
        return max(ARMS, key=lambda k: per[k][mask].mean())

    winner = choose(clean)
    scores["selected"] = scores[winner]
    held_choices = [
        choose(clean & ~np.isin(np.arange(len(n)), ids)) for _, ids in c["folds"]
    ]
    parent = normalize(np.load(ANCHOR / f"{PREFIX}-temporal.npy"), n)
    scores["strict"] = parent
    scores["strict_plus_increment"] = parent + 0.125 * (
        normalize(scores["hybrid"], n) - normalize(scores["ce"], n)
    )
    result = {
        "protocol": spec,
        "source_checkpoint_sha256": CHECKPOINT,
        "key_order_sha256": digest(keys.astype("<i4")),
        "source_val_scores": {k: blend.sha256(p) for k, p in paths.items()},
        "objective": {
            "ce": CE_WEIGHT,
            "pair": 1 - CE_WEIGHT,
            "pair_scale": PAIR_SCALE,
            "normalization": "sum all logistic losses * absolute full-list NDCG swap change per source feed, divided by its count of positive-negative pairs, then by 64 logical feeds",
            "pairs": "all real click/nonclick pairs",
            "tie_order": "unclicked first, then original index",
            "temperature": 1.0,
        },
        "selection": {
            "forward": winner,
            "folds": held_choices,
            "clean_early_feeds": int(clean.sum()),
            "criterion": "highest NDCG on buyer-disjoint early only; CE wins ties",
        },
        **measure(
            meta,
            target,
            y,
            f,
            u,
            off,
            n,
            rows,
            {"clean_early": clean, "early": early, "late": late},
            scores,
        ),
    }
    json_out(OUT / "forward-results.json", result)
    json_out(Path(__file__).with_name("forward-results.json"), result)
    print("forward results", result["selection"], result["official"], flush=True)


def complete(c):
    meta, off, n, rows, _, target, y, f, u, clean, early, late = audit(c)
    result = json.loads((OUT / "forward-results.json").read_text())
    assert result["source_checkpoint_sha256"] == CHECKPOINT
    tt, _, _, gt = layout("test")
    tk = np.column_stack(
        [tt["feed_id"].to_numpy()[gt], np.load(blend.FLAT / "test/cand_item_id.npy")]
    )
    total = {k: np.zeros(len(tk), "f8") for k in ARMS}
    out = {k: np.full(len(rows), np.nan, "f4") for k in (*ARMS, "selected")}
    info = []
    for j, (fit, held) in enumerate(c["folds"]):
        rec = json.loads((OUT / f"fold{j}/complete.json").read_text())
        assert rec["source_sha256"] == CHECKPOINT
        for name, sha in rec["files"].items():
            assert blend.sha256(Path(name)) == sha
        m = np.isin(np.arange(len(n)), held)[rows]
        for k, files in rec["streams"].items():
            out[k][m] = np.load(files["val"])
            total[k] += np.load(files["test"])
        winner = result["selection"]["folds"][j]
        out["selected"][m] = out[winner][m]
        trained = fit[c["clean"][fit]]
        fu = u[trained]
        hu = u[held]
        common = np.intersect1d(fu[fu > 0], hu[hu > 0])
        assert not len(common)
        info.append(
            {
                "fold": j,
                "held_feeds": len(held),
                "fit_feeds": len(trained),
                "known_held_buyers_in_fit": len(common),
                "updates": rec["protocol"]["steps"],
                "ce_reused": rec["reused_ce"],
                "max_cuda_bytes": rec["gpu_peak_bytes"],
                "flat_roster_sha256": rec["protocol"]["ordered_flat_fidx_sha256"],
                "batch_lengths_sha256": rec["protocol"]["batch_sizes_sha256"],
            }
        )
    for a in out.values():
        assert np.isfinite(a).all()
    strict = normalize(np.load(ANCHOR / f"{PREFIX}-oof.npy"), n)
    out["strict"] = strict
    out["strict_plus_increment"] = strict + 0.125 * (
        normalize(out["hybrid"], n) - normalize(out["ce"], n)
    )
    result["oof"] = measure(
        meta,
        target,
        y,
        f,
        u,
        off,
        n,
        rows,
        {"all": np.ones_like(clean), "early": early, "late": late},
        out,
    )
    np.testing.assert_allclose(
        result["oof"]["official"]["strict"]["all"],
        0.38595891473824556,
        atol=2e-9,
        rtol=0,
    )
    result["folds"] = info
    result["test_key_order_sha256"] = digest(tk.astype("<i4"))
    result["files"] = {}
    for arm in (*ARMS, "selected", "strict_plus_increment"):
        write_array(OUT / f"{arm}-oof.npy", out[arm])
    for arm in ARMS:
        s = (total[arm] / len(c["folds"])).astype("f4")
        write_array(OUT / f"{arm}-test.npy", s)
        result["files"][arm] = blend.serialize_submission(
            OUT / f"submission-{arm}.parquet", s, tk, blend.TEMPLATE
        )
    result["selected_test_file"] = result["files"][result["selection"]["forward"]]
    json_out(OUT / "results.json", result)
    json_out(Path(__file__).with_name("results.json"), result)
    print("complete", result["oof"]["official"], result["files"], flush=True)
