"""Measure standalone source transfer, strictly past target transfer, and a fixed stochastic-ensemble overlay."""

from pathlib import Path
import json
import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_flat, read_feeds, rows_of_feeds
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_quant_profile.features import OUT as PROFILE
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import SOURCE, ANCHOR, OUT as VIEWS
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .bank import OUT
from .transfer import ARM, load

STOCH = VIEWS / "stochastic-bounded"


def source_eval():
    b = load("source")
    hold = np.flatnonzero(~b["source_fit"])
    train = read_feeds("train")
    tab = train[b["ids"][hold]]
    n = b["n"][hold]
    g = np.repeat(np.arange(len(n)), n)
    uids = b["user"][hold]
    fids = b["feed"][hold]
    rawrows = rows_of_feeds(tab["cand_off"].to_numpy(), n)
    y = read_flat("train", "cand_target")[rawrows]
    keys = rows_of_feeds(b["n"].cumsum()[hold] - n, n)
    base = np.load(OUT / "source-base.npy")[keys]
    arrays = {k: np.load(OUT / f"{k}-source.npy") for k in ARM}
    arrays["raw"] = base
    labels = pl.DataFrame(
        dict(
            feed_id=fids[g],
            item_id=read_flat("train", "cand_item_id")[rawrows],
            target=y,
        )
    )
    results = {}
    pv = {}
    for k, v in arrays.items():
        means, _ = scores.official_report(
            labels, v, tab, g, {"wave": np.ones(len(n), bool)}
        )
        pv[k] = score(n, y, v)
        np.testing.assert_allclose(means["wave"], pv[k].mean(), rtol=0, atol=2e-10)
        results[k] = means["wave"]
    return dict(
        feeds=len(n),
        metrics=results,
        paired={
            k: blend.pair(pv["local"], pv[k], uids, fids)
            for k in ("global", "shuffled", "raw")
        },
    )


def entropy(v, n, y):
    off = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    z = v.astype("f8")
    top = np.maximum.reduceat(z, off)
    exp = np.exp(z - top[g])
    return (
        np.log(np.add.reduceat(exp, off))
        + top
        - np.add.reduceat(y * z, off) / np.maximum(1, np.add.reduceat(y, off))
    )


def gradient_probe(v, n, ground):
    f = load("val")
    x = np.load(OUT / "val-rows.npy", mmap_mode="r")
    base = np.load(OUT / "val-base.npy")
    nn = n.cumsum() - n
    direction = np.random.default_rng(90731).normal(size=len(f["grad"][0]))
    direction /= np.linalg.norm(direction)
    errs = []
    for j in np.linspace(0, len(n) - 1, 37, dtype=int):
        sl = slice(nn[j], nn[j] + n[j])
        s = base[sl].astype("f8")
        rows = x[sl].astype("f8")
        click = ground[sl].astype("f8")
        click /= click.sum()
        adj = rows @ direction

        def loss(h):
            z = s + h * adj
            a = z.max()
            return np.log(np.exp(z - a).sum()) + a - click @ z

        derivative = (loss(1e-4) - loss(-1e-4)) / (2e-4)
        errs.append(abs(derivative + f["grad"][j] @ direction))
    assert max(errs) < 1e-6
    return dict(feeds=len(errs), max_directional_gradient_abs_error=max(errs))


def run():
    if (OUT / "results.json").exists():
        return
    rep = dict(
        bank=json.loads((OUT / "bank.json").read_text()),
        transfer=json.loads((OUT / "transfer.json").read_text()),
        source_hold=source_eval(),
        fixed_share=0.125,
        standalone={},
        fixed={},
        paired={},
        submission={},
    )
    declared = json.loads((STOCH / "results.json").read_text())
    v, g, labels, t, keys, waves, early = split_data()
    ground = labels["target"].to_numpy()
    buyer = v["user_id"].to_numpy()
    feed = v["feed_id"].to_numpy()
    rep["finite_difference"] = gradient_probe(v, v["M"].to_numpy(), ground)
    raw_from_source = {k: np.load(OUT / f"from_source_{k}-val.npy") for k in ARM}
    rep["from_source_only"] = {}
    for mode, mask in (("all", waves["all"]), ("late", waves["late"])):
        pv = {
            k: score(v["M"].to_numpy(), ground, a)[mask]
            for k, a in raw_from_source.items()
        }
        rep["from_source_only"][mode] = {
            "NDCG": {k: float(vals.mean()) for k, vals in pv.items()},
            "local_minus_shuffled": blend.pair(
                pv["local"], pv["shuffled"], buyer[mask], feed[mask]
            ),
        }
    for tag, tab in (("val", v), ("test", t)):
        n = tab["M"].to_numpy()
        base = np.load(OUT / f"{tag}-base.npy")
        core = zscore(np.load(PROFILE / f"native-{tag}.npy"), n)
        np.testing.assert_array_equal(core, zscore(base, n))
        tree = zscore(np.load(PROFILE / f"baseline-{tag}.npy"), n) - core
        eg = zscore(zscore(np.load(SOURCE / f"early-{tag}.npy"), n), n)
        sd = zscore(np.load(STOCH / f"log_mean_probability-{tag}.npy"), n) - zscore(
            np.load(STOCH / f"deterministic-{tag}.npy"), n
        )
        for stage in ("oof", "temporal") if tag == "val" else ("test",):
            anchor = (
                0.875 * zscore(np.load(ANCHOR / f"{stage}.npy"), n)
                + 0.125 * eg
                + 0.125 * tree
                + 0.125 * sd
            )
            raw = {
                "raw": base,
                **{k: np.load(OUT / f"{stage}-{k}-{tag}.npy") for k in ARM},
            }
            combined = {
                k: anchor + 0.125 * (zscore(a, n) - core) for k, a in raw.items()
            }
            write_array(OUT / f"fixed-local-{stage}.npy", combined["local"])
            if stage == "test":
                for k, arr in (
                    ("standalone", raw["local"]),
                    ("fixed", combined["local"]),
                ):
                    rep["submission"][k] = blend.serialize_submission(
                        OUT / f"neighbor-gradient-{k}.parquet",
                        arr,
                        keys,
                        blend.TEMPLATE,
                    )
                checked = OUT / "base-check.parquet"
                basefile = blend.serialize_submission(
                    checked, anchor, keys, blend.TEMPLATE
                )
                assert basefile["sha256"] == declared["submission"]["sha256"]
                checked.unlink()
                rep["baseline_sha256"] = basefile["sha256"]
                rep["test_changes"] = blend.test_changes(
                    combined["local"],
                    anchor,
                    np.repeat(np.arange(len(n)), n),
                    n,
                    keys[:, 1],
                )
                continue
            mask = waves["all" if stage == "oof" else "late"]
            group = (
                {"wave": mask, "clean_early": early}
                if stage == "oof"
                else {"wave": mask}
            )
            rep["paired"][stage] = {}
            for label, arrs in (("standalone", raw), ("fixed", combined)):
                local = {}
                pv = {}
                for k, a in arrs.items():
                    means, sig = scores.official_report(labels, a, v, g, group)
                    vals = score(n, ground, a)
                    pv[k] = vals[mask]
                    for name, m in group.items():
                        np.testing.assert_allclose(
                            means[name], vals[m].mean(), atol=2e-10, rtol=0
                        )
                    means["nll"] = float(entropy(a, n, ground)[mask].mean())
                    local[k] = means
                    rep["organizer"] = sig
                rep[label][stage] = local
                rep["paired"][stage][label] = {
                    a + "_minus_" + b: blend.pair(pv[a], pv[b], buyer[mask], feed[mask])
                    for a, b in (
                        ("local", "shuffled"),
                        ("local", "global"),
                        ("local", "raw"),
                        ("global", "raw"),
                    )
                }
            np.testing.assert_allclose(
                rep["fixed"][stage]["raw"]["wave"],
                declared[stage]["fixed"],
                rtol=0,
                atol=2e-10,
            )
    for p in (OUT / "results.json", Path(__file__).with_name("results.json")):
        json_out(p, rep)
    print(rep["standalone"], rep["fixed"], rep["submission"], flush=True)


if __name__ == "__main__":
    run()
