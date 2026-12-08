"""Evaluate frozen nest strengths on held official slates, late wave, and test template."""

import json
from pathlib import Path
import numpy as np
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_neighbor_gradients.evaluate import entropy
from ..dec05_student_stale_category.infer import OUT as ANCHOR
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .geometry import OUT, PROFILE, CUTS
from .fit import NAMES, load_edges, apply, axes

SHARE = 0.125


def diagnostics(table, n, truth, values, e, m):
    g = np.repeat(np.arange(len(n)), n)
    off = n.cumsum() - n
    total = np.add.reduceat(truth.astype("i8"), off)
    rep = {}
    for tag in ("geometry", "shuffled"):
        a, b = axes(e, tag == "shuffled")
        q = e["group"]
        z = values["raw"].astype("f8")
        p = np.exp(z - np.maximum.reduceat(z, off)[g])
        p /= np.add.reduceat(p, off)[g]
        for lev, band in [
            ("medium", e["cos"] < CUTS[1]),
            ("close", e["cos"] >= CUTS[1]),
        ]:
            which = m[q] & band
            count = np.bincount(q[which], minlength=len(n))
            seen = (count > 0) & m
            if not seen.any():
                continue
            hit = np.bincount(
                q[which],
                weights=(truth[a[which]].astype("f8") + truth[b[which]])
                / total[q[which]],
                minlength=len(n),
            )
            pred = np.bincount(
                q[which], weights=p[a[which]] + p[b[which]], minlength=len(n)
            )
            residual = (hit - pred)[seen]
            rep[tag + "_" + lev] = dict(
                pairs=int(which.sum()),
                covered_feeds=int(seen.sum()),
                mean_observed_click_mass=float(hit[seen].mean()),
                mean_predicted_pair_mass=float(pred[seen].mean()),
                mean_observed_minus_predicted=float(residual.mean()),
                ci95=blend.bootstrap(
                    residual,
                    table["user_id"].to_numpy()[seen],
                    table["feed_id"].to_numpy()[seen],
                    48913,
                ),
            )
    return rep


def run():
    if (OUT / "results.json").exists():
        return
    fit = json.loads((OUT / "fit.json").read_text())
    geometry = json.loads((OUT / "geometry.json").read_text())
    certified = json.loads((ANCHOR / "stochastic.json").read_text())
    anchor_sha = certified["submission"]["sha256"]
    assert blend.sha256(ANCHOR / "stale-category-stochastic.parquet") == anchor_sha
    v, g, labels, t, keys, ws, _ = split_data()
    y = labels["target"].to_numpy()
    f = v["feed_id"].to_numpy()
    u = v["user_id"].to_numpy()
    rep = dict(
        params=fit["params"],
        source=fit["metrics"],
        validation_label_use="only evaluation; nests and sham ranks use four frozen native source models",
        anchor_sha256=anchor_sha,
        transfer_share=SHARE,
        geometry=geometry["splits"],
        metrics={},
        paired={},
        mass_diagnosis={},
        submission={},
        changes={},
    )
    for s, tab in [("val", v), ("test", t)]:
        n = tab["M"].to_numpy().astype("i8")
        base = np.load(PROFILE / f"native-{s}.npy")
        e = load_edges(s)
        own = {k: apply(base, e, fit["params"], k) for k in NAMES}
        # Every unpaired point has exactly its original logit. Both paired alternatives have the very same offset.
        paired = np.r_[e["left"], e["right"]]
        other = np.ones(len(base), bool)
        other[paired] = False
        np.testing.assert_array_equal(own["geometry"][other], base[other])
        np.testing.assert_allclose(
            (own["geometry"][e["left"]] - base[e["left"]]),
            (own["geometry"][e["right"]] - base[e["right"]]),
            rtol=0,
            atol=5.0e-7,
        )
        z = zscore(base, n)
        mix = {k: SHARE * (zscore(vec, n) - z) for k, vec in own.items()}
        for stage in ("oof", "temporal") if s == "val" else ("test",):
            anchor = np.load(ANCHOR / f"stochastic-skip-{stage}.npy")
            direct = {k: apply(anchor, e, fit["params"], k) for k in NAMES}
            fixed = {k: anchor + val for k, val in mix.items()}
            if stage == "test":
                assert len(n) == 28595 and len(base) == 2904806
                parent = OUT / "parent-replay.parquet"
                replay = blend.serialize_submission(
                    parent, anchor, keys, blend.TEMPLATE
                )
                assert replay["sha256"] == anchor_sha
                parent.unlink()
                for name, pred in [
                    ("native", own),
                    ("direct", direct),
                    ("fixed", fixed),
                ]:
                    write_array(OUT / f"{name}-test.npy", pred["geometry"])
                    rep["submission"][name] = blend.serialize_submission(
                        OUT / f"nested-{name}.parquet",
                        pred["geometry"],
                        keys,
                        blend.TEMPLATE,
                    )
                    rep["changes"][name] = blend.test_changes(
                        pred["geometry"],
                        pred["raw"],
                        np.repeat(np.arange(len(n)), n),
                        n,
                        keys[:, 1],
                    )
                continue
            mask = ws["all" if stage == "oof" else "late"]
            by = rep["metrics"][stage] = {}
            pair = rep["paired"][stage] = {}
            for method, variants in [
                ("native", own),
                ("direct", direct),
                ("fixed", fixed),
            ]:
                by[method] = {}
                pair[method] = {}
                nd = {}
                losses = {}
                write_array(OUT / f"{method}-{stage}.npy", variants["geometry"])
                for k, ar in variants.items():
                    met, rep["organizer"] = scores.official_report(
                        labels, ar, v, g, {"wave": mask}
                    )
                    nd[k] = score(n, y, ar)[mask]
                    losses[k] = entropy(ar, n, y)[mask]
                    np.testing.assert_allclose(
                        nd[k].mean(), met["wave"], atol=2e-10, rtol=0
                    )
                    by[method][k] = dict(ndcg=met["wave"], nll=float(losses[k].mean()))
                for k in ("raw", "shuffled", "shuffled_refit"):
                    diff = losses["geometry"] - losses[k]
                    pair[method][k] = dict(
                        ndcg=blend.pair(nd["geometry"], nd[k], u[mask], f[mask]),
                        delta_nll=float(diff.mean()),
                        nll_ci95=blend.bootstrap(diff, u[mask], f[mask], 73125),
                    )
            np.testing.assert_allclose(
                by["direct"]["raw"]["ndcg"],
                {"oof": 0.386809162313, "temporal": 0.388678841042}[stage],
                atol=2e-10,
                rtol=0,
            )
            rep["mass_diagnosis"][stage] = diagnostics(v, n, y, own, e, mask)
            print(
                "wave",
                stage,
                by["native"]["geometry"],
                by["direct"]["geometry"],
                by["fixed"]["geometry"],
                flush=True,
            )
    for p in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
