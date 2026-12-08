"""Compare the source-depth by target-adaptation interaction for mean(1,2) and fixed epoch 5."""

import json
from pathlib import Path

import numpy as np
from avito_ranker.metrics import ndcg_per_feed

from ..dec04_ensemble.mixer import layout
from ..dec04_readout.ridge import zscore
from ..dec04_stack.scores import official_report
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_native_lambdaloss.evaluate import audit
from ..dec05_native_lambdaloss.train import CE
from ..dec05_native_lambdaloss.train import OUT as LAMBDA
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .prepare import E5, OUT, SOURCE, STUDENT

CASES = ("mean_before", "mean_after", "epoch5_before", "epoch5_after")


def fixed(stage, sizes, raw):
    a = np.load(OUT / f"{stage}-shared.npy")
    d = np.load(OUT / f"{'test' if stage == 'test' else 'val'}-tree-delta.npy")
    return {
        k: a + 0.125 * zscore(zscore(p, sizes), sizes) + 0.125 * d
        for k, p in raw.items()
    }


def compare(c, stage, raw, masks):
    meta, off, n, rows, keys, target, y, f, u, _, _, _ = audit(c)
    if not all(v.shape == (len(rows),) and np.isfinite(v).all() for v in raw.values()):
        raise ValueError(f"Invalid {stage} score lengths or values")
    results = {}
    ensembles = fixed(stage, n, raw)
    for name, scores in (("solo", raw), ("fixed_ensemble", ensembles)):
        per = {k: ndcg_per_feed(s, y, off, n) for k, s in scores.items()}
        met = {
            k: official_report(target, s, meta, rows, masks)[0]
            for k, s in scores.items()
        }
        for k, r in met.items():
            np.testing.assert_allclose(
                list(r.values()),
                [per[k][v].mean() for v in masks.values()],
                rtol=0,
                atol=2e-9,
            )
        p = {
            f"{a}_vs_{b}": {
                w: blend.pair(per[a][m], per[b][m], u[m], f[m])
                for w, m in masks.items()
            }
            for a, b in (
                ("mean_after", "mean_before"),
                ("epoch5_after", "epoch5_before"),
                ("epoch5_before", "mean_before"),
                ("epoch5_after", "mean_after"),
            )
        }
        g5 = per["epoch5_after"] - per["epoch5_before"]
        g12 = per["mean_after"] - per["mean_before"]
        p["epoch5_adaptation_gain_vs_mean_adaptation_gain"] = {
            w: blend.pair(g5[m], g12[m], u[m], f[m]) for w, m in masks.items()
        }
        results[name] = {"official": met, "paired": p}
    for k in ("epoch5_before", "epoch5_after"):
        write_array(OUT / f"{k}-{stage}.npy", raw[k])
        write_array(OUT / f"ensemble-{k}-{stage}.npy", ensembles[k])
    results["flat_keys_sha256"] = digest(keys.astype("<i4"))
    return results


def forward(c, spec):
    *_, clean, early, late = audit(c)
    _, _, _, rows = layout("val")
    used = (early | late)[rows]
    streams = {
        "mean_before": CE / "forward/parent-val.npy",
        "mean_after": CE / "forward/val-val.npy",
        "epoch5_before": OUT / "forward/before.npy",
        "epoch5_after": OUT / "forward/after.npy",
    }
    raw = {}
    for k, p in streams.items():
        s = np.load(p)
        assert not s[~used].any()
        original = np.load(
            SOURCE / "early-val.npy"
            if k.startswith("mean")
            else STUDENT / "source-val.npy"
        )
        s[~used] = original[~used]
        raw[k] = s
    result = {
        "scope": "epoch5 fixed on the disjoint 4096-feed source-dev group before target adaptation; no further checkpoint or mixture selection",
        "source_sha256": E5,
        "protocol": spec,
        "scores_sha256": {k: blend.sha256(p) for k, p in streams.items()},
        "forward": compare(
            c, "temporal", raw, {"clean_early": clean, "early": early, "late": late}
        ),
    }
    json_out(OUT / "forward-results.json", result)
    json_out(Path(__file__).with_name("forward-results.json"), result)
    print("forward results", result["forward"]["solo"], flush=True)


def complete(c):
    result = json.loads((OUT / "forward-results.json").read_text())
    _, _, n, g = layout("val")
    t, _, nt, gt = layout("test")
    tk = np.column_stack(
        [t["feed_id"].to_numpy()[gt], np.load(blend.FLAT / "test/cand_item_id.npy")]
    )
    oof = {k: np.full(len(g), np.nan, "f4") for k in CASES}
    rawtest = np.zeros(len(tk), "f8")
    folds = []
    for j, (_, ids) in enumerate(c["folds"]):
        name = f"fold{j}"
        m = np.isin(np.arange(len(n)), ids)[g]
        dest = OUT / name
        rec = json.loads((dest / "complete.json").read_text())
        old = json.loads((LAMBDA / name / "complete.json").read_text())
        pr = json.loads((CE / name / "complete.json").read_text())
        mean_before = CE / name / pr["device"] / "oof-parent.npy"
        assert blend.sha256(mean_before) == pr["files"]["oof-parent.npy"]
        mean_after = Path(old["streams"]["ce"]["val"])
        assert blend.sha256(mean_after) == old["files"][str(mean_after)]
        for k, p in (
            ("epoch5_before", dest / "before.npy"),
            ("epoch5_after", dest / "after.npy"),
            ("mean_before", mean_before),
            ("mean_after", mean_after),
        ):
            oof[k][m] = np.load(p)
        for fn, sha in rec["files"].items():
            assert blend.sha256(dest / fn) == sha
        rawtest += np.load(dest / "test.npy")
        folds.append(rec)
    result["oof"] = compare(c, "oof", oof, {"all": np.ones(len(n), bool), **c["waves"]})
    test = {
        "mean_before": np.load(CE / "parent-test.npy"),
        "mean_after": np.load(LAMBDA / "ce-test.npy"),
        "epoch5_before": np.load(OUT / "original-test.npy"),
        "epoch5_after": (rawtest / len(folds)).astype("f4"),
    }
    ensembled = fixed("test", nt, test)
    result["test_flat_keys_sha256"] = digest(tk.astype("<i4"))
    result["folds"] = folds
    result["files"] = {}
    for k, s in (
        ("epoch5-ft", test["epoch5_after"]),
        ("ensemble-epoch5-ft", ensembled["epoch5_after"]),
    ):
        write_array(OUT / f"{k}-test.npy", s)
        result["files"][k] = blend.serialize_submission(
            OUT / f"submission-{k}.parquet", s, tk, blend.TEMPLATE
        )
    json_out(OUT / "results.json", result)
    json_out(Path(__file__).with_name("results.json"), result)
    print("complete", result["oof"]["solo"]["official"], result["files"], flush=True)
