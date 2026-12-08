"""Transfer only the part of the native score introduced by source-trained calibration."""

import argparse
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, layout
from ..dec04_readout.ridge import bootstrap, score, zscore
from ..dec04_signal.competition import load
from ..fdx_pilot import blend, verify
from .evaluate import CHECKPOINTS
from .roster import MODELS, OUT

STEPS = (0.0, 0.25, 0.5, 1.0)


def innovation(split, n, tree):
    p = np.load(
        (OUT / "trees" / f"{split}.npy") if tree else OUT / f"conditional-{split}.npy"
    )
    members = np.column_stack(
        [zscore(np.load(f / f"{k}-{split}.npy"), n) for f, k in MODELS.values()]
    )
    equal = members.mean(1)
    return zscore(p, n) - zscore(equal, n)


def main(tree):
    f, _, n, g = layout("val")
    ft, _, nt, gt = layout("test")
    d = innovation("val", n, tree)
    y = load("val", "cand_target")
    u, ts, fi = (f[k].to_numpy() for k in ("user_id", "timestamp", "feed_id"))
    tu = ft["user_id"].to_numpy()
    late = ts > validation.TUNE_END
    early = (ts > validation.FIT_END) & ~late
    clean = early & ~np.isin(u, u[late & (u > 0)]) & ~np.isin(u, tu[tu > 0])
    gid = np.where(u > 0, u, -1 - fi.astype("i8"))
    uniq, inv = np.unique(gid, return_inverse=True)
    fold = (np.random.default_rng(20261205).permutation(len(uniq)) % 5)[inv]
    assert clean.sum() == 2052
    key = np.column_stack([fi[g], load("val", "cand_item_id")])
    label = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, key
    )
    np.testing.assert_array_equal(y, label["target"].to_numpy())
    official, sig = validation.organizer_scorer(C / "baseline.zip")
    folder = (OUT / "trees" if tree else OUT) / "residual"
    folder.mkdir(exist_ok=True, parents=True)
    r = dict(official=sig, kind="tree" if tree else "linear", transfers={})
    test_key = np.column_stack(
        [ft["feed_id"].to_numpy()[gt], load("test", "cand_item_id")]
    )
    td = innovation("test", nt, tree)
    for tag in ("strict_gradient", "historical_gradient"):
        anchor = {
            k: np.load(CHECKPOINTS / f"{tag}-{k}.npy")
            for k in ("oof", "temporal", "test")
        }
        z = {k: zscore(p, nt if k == "test" else n) for k, p in anchor.items()}
        gr = np.stack(
            [
                score(n, y, (z["temporal"] + a * d) if a else anchor["temporal"])
                for a in STEPS
            ]
        )
        weights = {
            k: STEPS[np.argmax(gr[:, clean if k < 0 else clean & (fold != k)].mean(1))]
            for k in range(-1, 5)
        }
        row = dict(weights=weights, waves={})
        for name, kind, mask in [
            ("all", "oof", np.full(len(n), True)),
            ("early", "temporal", early),
            ("late", "temporal", late),
        ]:
            b = anchor[kind]
            w = (
                weights[-1]
                if kind == "temporal"
                else np.array([weights[k] for k in fold], dtype="f4")[g]
            )
            selected = np.where(np.asarray(w) > 0, z[kind] + w * d, b)
            policies = dict(base=b, selected=selected, fixed_half=z[kind] + 0.5 * d)
            per = {k: score(n, y, p)[mask] for k, p in policies.items()}
            metric = official(
                label.select("feed_id", "target")
                .with_columns(pl.Series("score", selected))
                .filter(mask[g])
            )
            np.testing.assert_allclose(
                metric["ndcg"], per["selected"].mean(), atol=1.0e-10, rtol=0.0
            )
            diff = per["selected"] - per["base"]
            row["waves"][name] = dict(
                ndcg={k: float(v.mean()) for k, v in per.items()},
                delta=float(diff.mean()),
                ci95=bootstrap(diff, u[mask], fi[mask], 53045),
            )
            if name != "early":
                np.save(folder / f"{tag}-{kind}.npy", selected)
        test = z["test"] + weights[-1] * td if weights[-1] else anchor["test"]
        row["test"] = blend.serialize_submission(
            folder / f"{tag}-submission.parquet", test, test_key, blend.TEMPLATE
        )
        r["transfers"][tag] = row
        print(tag, weights, {s: v["ndcg"] for s, v in row["waves"].items()}, flush=True)
    (folder / "results.json").write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tree", action="store_true")
    main(p.parse_args().tree)
