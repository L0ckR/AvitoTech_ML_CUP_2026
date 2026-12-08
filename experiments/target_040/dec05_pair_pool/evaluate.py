"""Compare simplex objectives on identical feeds and publish the pre-existing selection rule."""

import json

import numpy as np

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_source_meta.evaluate import BASE, FIXED, FROZEN, GRID, publish
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .fit import FIRST, OUT

ARMS = ("positive", "uniform", "delta")
MODES = ("oof", "temporal", "test")


def main():
    v, g, labels, test, keys, masks, clean = split_data()
    n, nt = v["M"].to_numpy(), test["M"].to_numpy()
    u, f = (v[k].to_numpy() for k in ("user_id", "feed_id"))
    y = labels["target"].to_numpy()
    folds = buyer_fold(u, f, 5)
    if ridge.digest(FIRST / "fixed/submission.parquet") != FROZEN["fixed"]:
        raise ValueError("Frozen 12.5% submission changed")

    def measured(vo, vf):
        oa, sc = scores.official_report(labels, vo, v, g, {"all": masks["all"]})
        fw, _ = scores.official_report(
            labels, vf, v, g, {k: masks[k] for k in ("early", "late")}
        )
        p, q = ridge.score(n, y, vo), ridge.score(n, y, vf)
        np.testing.assert_allclose(
            [p.mean(), q[masks["early"]].mean(), q[masks["late"]].mean()],
            [oa["all"], fw["early"], fw["late"]],
            rtol=0,
            atol=2e-10,
        )
        return {**oa, **fw, "clean_early": float(q[clean].mean())}, (p, q), sc

    def compare(p, q):
        return {
            k: blend.pair(p[i][masks[k]], q[i][masks[k]], u[masks[k]], f[masks[k]])
            for i, k in enumerate(("all", "late"))
        }

    incumbent = [np.load(BASE / f"strict_gradient-{tag}.npy") for tag in MODES]
    scale = (n, n, nt)
    base = [ridge.zscore(a, s) for a, s in zip(incumbent, scale, strict=True)]
    raw = {
        arm: [
            np.load((FIRST if arm == "positive" else OUT) / f"{arm}-{tag}.npy")
            for tag in MODES
        ]
        for arm in ARMS
    }
    z = {
        arm: [ridge.zscore(a, s) for a, s in zip(arrays, scale, strict=True)]
        for arm, arrays in raw.items()
    }

    def mix(arm, w, mode):
        if w == 0:
            return incumbent[mode]
        return (1 - w) * base[mode] + w * z[arm][mode]

    anchor, pa, sc = measured(*incumbent[:2])
    report = {
        "fit": json.loads((OUT / "fit.json").read_text()),
        "anchor": anchor,
        "organizer": sc,
        "fixed_weight": FIXED,
        "arms": {},
    }
    per = {}
    for arm in ARMS:
        arm_report = {}
        for variant in ("standalone", "fixed"):
            arr = (
                raw[arm][:2]
                if variant == "standalone"
                else [mix(arm, FIXED, m) for m in (0, 1)]
            )
            m, p, _ = measured(*arr)
            per[arm, variant] = p
            arm_report[variant] = {"official": m, "vs_strict": compare(p, pa)}
            for other in ARMS[: ARMS.index(arm)]:
                arm_report[variant]["vs_" + other] = compare(p, per[other, variant])
            print(arm, variant, m, flush=True)
        report["arms"][arm] = arm_report
    for variant, expected in (
        ("standalone", (0.385884060782, 0.388576035485)),
        ("fixed", (0.386175163285, 0.388137986905)),
    ):
        met = report["arms"]["positive"][variant]["official"]
        np.testing.assert_allclose(
            [met["all"], met["late"]], expected, atol=2e-10, rtol=0
        )

    def choices(m):
        rr = m[g]
        ns = n[m]
        ys = y[rr]
        b = base[1][rr]

        def metric(values):
            return float(ridge.score(ns, ys, values).mean())

        solo = max(ARMS, key=lambda a: metric(raw[a][1][rr]))
        grid = {
            (a, w): metric((1 - w) * b + w * z[a][1][rr]) for a in ARMS for w in GRID
        }
        a, w = max(grid, key=grid.get)
        return {
            "solo": solo,
            "overlay": a,
            "weight": w,
            "clean_early": grid[a, w],
            "feeds": int(m.sum()),
        }

    chosen = choices(clean)
    cross = [choices(clean & (folds != k)) for k in range(5)]
    report["chosen_on_early"] = chosen
    report["choices_outside_each_buyer_fold"] = cross

    def selected(choice, kind, mode):
        if kind == "standalone":
            return raw[choice["solo"]][mode]
        if kind == "fixed":
            return mix(choice["solo"], FIXED, mode)
        return mix(choice["overlay"], choice["weight"], mode)

    for kind in ("standalone", "fixed", "overlay"):
        oof = np.empty_like(base[0])
        for k, cc in enumerate(cross):
            rr = (folds == k)[g]
            oof[rr] = selected(cc, kind, 0)[rr]
        forward = selected(chosen, kind, 1)
        pred = selected(chosen, kind, 2)
        m, p, _ = measured(oof, forward)
        dest = OUT / kind
        dest.mkdir(exist_ok=True)
        artifact = publish(dest, pred, keys)
        for tag, array in zip(MODES, (oof, forward, pred), strict=True):
            write_array(dest / f"{tag}.npy", array)
        report[kind] = {
            "official": m,
            "vs_strict": compare(p, pa),
            "submission": artifact,
        }
        if kind == "fixed":
            canonical = np.load(FIRST / "fixed/test.npy")
            report[kind]["test_vs_first_fixed"] = blend.test_changes(
                pred, canonical, np.repeat(np.arange(len(nt)), nt), nt, keys[:, 1]
            )
        print(kind, m, artifact["sha256"], flush=True)
    (OUT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
