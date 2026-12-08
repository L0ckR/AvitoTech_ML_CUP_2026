"""A shallow nonlinear residual over the source-locked native conditional head."""

import argparse
import json
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, layout
from ..dec04_readout.ridge import bootstrap, score
from ..dec04_signal.competition import load
from ..fdx_pilot import blend, verify
from .evaluate import CHECKPOINTS, WEIGHTS, combine
from .fit import inputs, permutations, design, offsets, poststrat, primary, boot_w
from .roster import OUT

TREE = OUT / "trees"


def prepare(split):
    frozen = np.load(OUT / "frozen.npz")
    f, n, y, pos, z, cc, v, _ = inputs(split)
    _, perm = permutations(f, n, cc, z)
    x, _ = design(f, n, z, cc, v)
    base = z @ frozen["convex"] + x @ frozen["conditional"]
    return f, n, y, pos, x, perm, base


def objective(base, y, n):
    starts = n.cumsum() - n
    hit = np.add.reduceat(y, starts)
    sw = poststrat(n) * (hit > 0)
    per = np.repeat(sw, n).astype("f4") * (len(y) / sw.sum())
    target = (y / np.repeat(hit.clip(1), n)).astype("f4")

    def obj(pred, data):
        a = (pred + base).astype("f4")
        p = np.exp(a - np.repeat(np.maximum.reduceat(a, starts), n))
        p /= np.repeat(np.add.reduceat(p, starts), n)
        return (p - target) * per, (per * p * (1 - p)).clip(0.00001)

    return obj


def train():
    TREE.mkdir(exist_ok=True, parents=True)
    f, n, y, pos, x, perm, base = prepare("source")
    part = np.load(OUT / "roster.npz")["partition"]
    tr, dev, held = (part == i for i in range(3))
    rr = np.repeat(tr, n)
    dr = np.repeat(dev, n)
    hr = np.repeat(held, n)
    exam = offsets(f, n, y, pos, tr)
    report = dict(
        base="source-selected conditional Newton correction",
        source_fit=int(tr.sum()),
        source_dev=int(dev.sum()),
        source_held=int(held.sum()),
        selected={},
        held={},
        dev_search={},
    )
    for key in ("real", "permuted"):
        inp = x if key == "real" else x[perm]
        nn = n[tr]
        label = y[rr]
        mod = lgb.train(
            dict(
                objective=objective(base[rr] + 0.85 * exam[rr], label, nn),
                metric="None",
                learning_rate=0.035,
                num_leaves=12,
                max_depth=4,
                min_data_in_leaf=250,
                lambda_l2=12.0,
                feature_fraction=0.95,
                max_bin=63,
                verbosity=-1,
                seed=55013,
                deterministic=True,
                force_col_wise=True,
                num_threads=2,
            ),
            lgb.Dataset(inp[rr], label=label),
            num_boost_round=128,
        )
        mod.save_model(str(TREE / (key + ".txt")))
        grid = [dict(dev=primary(n[dev], y[dr], base[dr]), rounds=0, weight=0.0)]
        for step in (16, 32, 64, 96, 128):
            add = mod.predict(inp[dr], num_iteration=step, num_threads=2).astype("f4")
            for w in (0.15, 0.45, 1.0):
                grid.append(
                    dict(
                        dev=primary(n[dev], y[dr], base[dr] + w * add),
                        rounds=step,
                        weight=w,
                    )
                )
        report["dev_search"][key] = grid
        report["selected"][key] = max(grid, key=lambda v: v["dev"])
        print("selected", key, report["selected"][key], flush=True)
    candidates = infer(x, perm, base, report["selected"])
    report["held"] = {}
    per = {k: score(n[held], y[hr], v[hr]) for k, v in candidates.items()}
    sw = poststrat(n[held])
    report["held"]["weighted"] = {
        k: float(np.average(v, weights=sw)) for k, v in per.items()
    }
    report["held"]["unweighted"] = {k: float(v.mean()) for k, v in per.items()}
    for j in ("base", "matched"):
        d = per["real"] - per[j]
        report["held"][f"real_vs_{j}"] = dict(
            delta=float(np.average(d, weights=sw)), ci95=boot_w(d, n[held])
        )
    (TREE / "source.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["held"], flush=True)


def infer(x, perm, base, cfg):
    pp = {"base": base}
    for key in ("real", "permuted", "matched"):
        c = cfg["real" if key in ("real", "matched") else "permuted"]
        m = "real" if key == "real" else "permuted"
        if c["weight"]:
            mod = lgb.Booster(model_file=str(TREE / (m + ".txt")))
            data = x if m == "real" else x[perm]
            out = mod.predict(data, num_iteration=c["rounds"], num_threads=2).astype(
                "f4"
            )
            pp[key] = base + c["weight"] * out
        else:
            pp[key] = base.copy()
    return pp


def evaluate():
    conf = json.loads((TREE / "source.json").read_text())["selected"]
    f, n, y, _, x, perm, base = prepare("val")
    pp = infer(x, perm, base, conf)
    del x, perm
    _, _, _, g = layout("val")
    ft, _, nt, gt = layout("test")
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
    r = dict(organizer=sig, standalone={}, transfers={}, test={})

    def measure(arms, mask, pairs):
        per = {}
        for k, p in arms.items():
            per[k] = score(n, y, p)[mask]
            s = official(
                label.select("feed_id", "target")
                .with_columns(pl.Series("score", p))
                .filter(mask[g])
            )
            np.testing.assert_allclose(s["ndcg"], per[k].mean(), rtol=0.0, atol=1.0e-10)
        q = dict(ndcg={k: float(v.mean()) for k, v in per.items()}, paired={})
        for a, b in pairs:
            d = per[a] - per[b]
            q["paired"][f"{a}_vs_{b}"] = dict(
                delta=float(d.mean()), ci95=bootstrap(d, u[mask], fi[mask], 55013)
            )
        return q

    waves = [("all", np.full(len(n), True)), ("early", early), ("late", late)]
    src = pp["real"]
    np.save(TREE / "val.npy", src)
    for name, mask in waves:
        r["standalone"][name] = measure(
            pp, mask, [("real", "base"), ("real", "matched")]
        )
        print(name, r["standalone"][name]["ndcg"], flush=True)
    if (
        conf["real"]["weight"] == 0
        and str(np.load(OUT / "frozen.npz")["primary"]) == "conditional"
    ):
        np.testing.assert_array_equal(src, np.load(OUT / "chosen-val.npy"))
        _, _, _, _, design_test, perm_test, score_test = prepare("test")
        # A zero correction is independent of every tree input and label.
        del design_test, perm_test
        np.testing.assert_array_equal(score_test, np.load(OUT / "chosen-test.npy"))
        original = json.loads((OUT / "official.json").read_text())
        r["identity"] = (
            "Source-dev selected zero. Confirmed exact equality with frozen conditional scores on every val and test row."
        )
        r["transfers"] = original["transfers"]
        r["test"] = original["test"]
        (TREE / "official.json").write_text(json.dumps(r, indent=2) + "\n")
        print(r["identity"], flush=True)
        return
    for parent in ("strict_gradient", "historical_gradient"):
        old = {
            k: np.load(CHECKPOINTS / f"{parent}-{k}.npy") for k in ("oof", "temporal")
        }
        stats = np.stack(
            [score(n, y, combine(old["temporal"], src, n, w)) for w in WEIGHTS]
        )
        ww = {
            k: WEIGHTS[
                np.argmax(stats[:, clean if k < 0 else clean & (fold != k)].mean(1))
            ]
            for k in range(-1, 5)
        }
        chrono = combine(old["temporal"], src, n, ww[-1])
        oof = old["oof"].copy()
        for w in set(ww.values()):
            rr = np.isin(fold, [k for k in range(5) if ww[k] == w])[g]
            oof[rr] = combine(old["oof"], src, n, w)[rr]
        results = {}
        folder = TREE / parent
        folder.mkdir(exist_ok=True)
        np.save(folder / "oof-val.npy", oof)
        np.save(folder / "temporal-val.npy", chrono)
        for nm, mask in waves:
            results[nm] = measure(
                dict(
                    base=old["oof" if nm == "all" else "temporal"],
                    tree=oof if nm == "all" else chrono,
                ),
                mask,
                [("tree", "base")],
            )
        r["transfers"][parent] = dict(weights=ww, waves=results)
    (TREE / "val.json").write_text(json.dumps(r, indent=2) + "\n")
    _, _, _, _, x, perm, base = prepare("test")
    t = infer(x, perm, base, conf)["real"]
    np.save(TREE / "test.npy", t)
    keys = np.column_stack([ft["feed_id"].to_numpy()[gt], load("test", "cand_item_id")])
    r["test"]["standalone"] = blend.serialize_submission(
        TREE / "submission-source.parquet", t, keys, blend.TEMPLATE
    )
    for parent, e in r["transfers"].items():
        q = combine(
            np.load(CHECKPOINTS / f"{parent}-test.npy"), t, nt, e["weights"][-1]
        )
        folder = TREE / parent
        np.save(folder / "test.npy", q)
        r["test"][parent] = blend.serialize_submission(
            folder / "submission.parquet", q, keys, blend.TEMPLATE
        )
    (TREE / "official.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r["test"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("train", "evaluate"))
    a = p.parse_args()
    (train if a.stage == "train" else evaluate)()
