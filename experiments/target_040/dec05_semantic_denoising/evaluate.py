"""Independent source and official target measurements with buyer-cluster intervals and complete test output."""

import json
from pathlib import Path
import lightgbm as lgb
import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_flat, rows_of_feeds
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_stale_category.infer import OUT as ANCHOR
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .check import run as check_source_windows
from .corpus import OUT
from .pretrain import hidden
from .ranker import EXTRA, MODES, metadata

SHARE = 0.125


def read(tag):
    return {k: np.load(OUT / f"score-{k}-{tag}.npy") for k in MODES}


def metrics(predictions, lab, t, n, g, y, mask, more):
    p = {}
    mc = {}
    f = t["feed_id"].to_numpy()[mask]
    u = t["user_id"].to_numpy()[mask]
    for k, v in predictions.items():
        obs, sig = scores.official_report(lab, v, t, g, {"wave": mask})
        pv = score(n, y, v)
        p[k] = pv[mask]
        np.testing.assert_allclose(obs["wave"], p[k].mean(), rtol=0, atol=2e-10)
        mc[k] = dict(
            ndcg=obs["wave"],
            all_clicked_ids_cold=float(pv[mask & more].mean()),
            at_least_one_clicked_id_seen=float(pv[mask & ~more].mean()),
        )
    pair = {}
    for k, other in [
        ("conditional", "plain"),
        ("conditional", "independent"),
        ("conditional", "shuffled"),
        ("independent", "plain"),
        ("independent", "shuffled"),
    ]:
        pair[k + "_minus_" + other] = blend.pair(p[k], p[other], u, f)
    return dict(
        models=mc, paired=pair, feeds=len(f), cold_positive=int((mask & more).sum())
    ), sig


def coldness(candidates, donor_ids, n, y=None):
    idx = np.searchsorted(donor_ids, candidates).clip(0, len(donor_ids) - 1)
    cold = donor_ids[idx] != candidates
    return float(cold.mean()), (
        np.add.reduceat(((~cold) & (y > 0)).astype("i4"), n.cumsum() - n) == 0
    ) if y is not None else None


def run():
    if (OUT / "results.json").exists():
        return
    check_source_windows()
    with np.load(OUT / "roster.npz") as data:
        hold = np.flatnonzero(~data["fit"])
    _, ta, _ = metadata("source")
    th = ta[hold]
    n = th["M"].to_numpy().astype("i8")
    g = np.repeat(np.arange(len(n)), n)
    rr = rows_of_feeds(th["cand_off"].to_numpy(), n)
    y = read_flat("train", "cand_target")[rr]
    items = read_flat("train", "cand_item_id")[rr]
    source_lab = pl.DataFrame(
        dict(feed_id=th["feed_id"].to_numpy()[g], item_id=items, target=y)
    )
    with np.load(OUT / "donors-history.npz") as a:
        donor_item = np.unique(a["item"])
        donor_item = donor_item[donor_item > 0]
    A = json.loads((ANCHOR / "stochastic.json").read_text())
    sha = blend.sha256(ANCHOR / "stale-category-stochastic.parquet")
    assert sha == A["submission"]["sha256"]
    rep = dict(
        raw_window_audit=json.loads((OUT / "audit.json").read_text()),
        corpus=json.loads((OUT / "corpus.json").read_text()),
        pretraining=json.loads((OUT / "pretrain.json").read_text()),
        training=json.loads((OUT / "training.json").read_text()),
        share=SHARE,
        untuned_without_validation_labels=True,
        anchor_sha256=sha,
        exact_warm_history_ids=len(donor_item),
        cold_candidate_fraction={},
        main={},
        ensemble={},
        correction={},
        submission={},
    )
    rep["historical_input_gains"] = {}
    for key in ("independent", "shuffled", "conditional"):
        model = lgb.Booster(model_file=str(OUT / f"{key}.lgb"))
        gain = model.feature_importance(importance_type="gain")
        names = model.feature_name()
        gains = {f: float(gain[names.index(f)] / gain.sum()) for f in EXTRA}
        rep["historical_input_gains"][key] = dict(
            share=sum(gains.values()),
            largest=sorted(gains, key=gains.get, reverse=True)[:3],
        )
    rep["cold_candidate_fraction"]["source"], cold = coldness(items, donor_item, n, y)
    rep["main"]["source"], rep["organizer"] = metrics(
        read("source"), source_lab, th, n, g, y, np.ones(len(n), bool), cold
    )
    with np.load(OUT / "source-history.npz") as a, np.load(OUT / "maps.npz") as b:
        rep["new_to_semantic_history"] = hidden(
            a["code"],
            a["item"],
            a["open"],
            hold,
            ta,
            {k: b[k] for k in b.files},
            novel=True,
        )
    v, g, lab, t, keys, ws, _ = split_data()
    y = lab["target"].to_numpy()
    for tag, tab in [("val", v), ("test", t)]:
        n = tab["M"].to_numpy().astype("i8")
        pred = read(tag)
        loc = {k: zscore(arr, n) for k, arr in pred.items()}
        item = read_flat(tag, "cand_item_id")
        rep["cold_candidate_fraction"][tag], cold = coldness(
            item, donor_item, n, y if tag == "val" else None
        )
        for stage in ("oof", "temporal") if tag == "val" else ("test",):
            anch = np.load(ANCHOR / f"stochastic-skip-{stage}.npy")
            a = zscore(anch, n)
            direct = {k: (1 - SHARE) * a + SHARE * v for k, v in loc.items()}
            diff = {k: anch + SHARE * (v - loc["plain"]) for k, v in loc.items()}
            if stage == "test":
                assert len(n) == 28595 and len(item) == 2904806
                tmp = OUT / "parent-proof.parquet"
                rr = blend.serialize_submission(tmp, anch, keys, blend.TEMPLATE)
                assert rr["sha256"] == sha
                tmp.unlink()
                for name, p in [
                    ("standalone", pred["conditional"]),
                    ("fixed", direct["conditional"]),
                    ("difference", diff["conditional"]),
                    ("pairwise-standalone", pred["independent"]),
                ]:
                    rep["submission"][name] = blend.serialize_submission(
                        OUT / f"denoising-{name}.parquet", p, keys, blend.TEMPLATE
                    )
                continue
            mask = ws["all" if stage == "oof" else "late"]
            uids = tab["user_id"].to_numpy()[mask]
            fids = tab["feed_id"].to_numpy()[mask]
            av = score(n, y, anch)[mask]
            anchor_score = float(av.mean())
            np.testing.assert_allclose(
                anchor_score,
                {"oof": 0.386809162313, "temporal": 0.388678841042}[stage],
                atol=2e-10,
                rtol=0,
            )
            for k, vals in [("main", pred), ("ensemble", direct), ("correction", diff)]:
                rp, rep["organizer"] = metrics(vals, lab, tab, n, g, y, mask, cold)
                rep[k][stage] = rp
                if k != "main":
                    rp["original"] = anchor_score
                    rp["vs_anchor"] = {
                        key: blend.pair(score(n, y, vals[key])[mask], av, uids, fids)
                        for key in ("conditional", "independent", "plain")
                    }
                    write_array(
                        OUT / f"{k}-conditional-{stage}.npy", vals["conditional"]
                    )
                print(
                    stage,
                    k,
                    rp["models"]["conditional"],
                    rp["paired"]["conditional_minus_plain"],
                    flush=True,
                )
    for p in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
