"""Verify all source-only metarankers against the limited incumbent and export keyed test files."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .roster import RICH, directory

ARMS = ("equal", "positive", "signed")
FIXED = 0.125
GRID = (0.0, 0.0625, 0.125, 0.25, 0.5, 0.75, 1.0)
BASE = RICH / "comparison"
FROZEN = {
    "fixed": "b48011c54ec2e3591cd061c6cafb8510dc358753e806641d49cf827bb6978163",
    "standalone": "2aed152610555a5f7a516d2f6ba5a8216c63f8cc0fd84fbb733c1c0f0aa6026d",
    "overlay": "1bc7c3e9166bd1da756098a68ffef768614943bc5212c896c7b93aee64c23f5a",
}


def publish(area, pred, keys, expected=None):
    dest = area / "submission.parquet"
    with TemporaryDirectory(dir=area) as temp:
        candidate = Path(temp) / dest.name
        note = blend.serialize_submission(candidate, pred, keys, blend.TEMPLATE)
        if expected and note["sha256"] != expected:
            raise ValueError(
                f"{area} differs from its fixed release; use a separate experiment directory"
            )
        if not dest.is_file() or ridge.digest(dest) != note["sha256"]:
            candidate.replace(dest)
    note["file"] = str(dest)
    return note


def main(student=False):
    out = directory(student)
    v, g, labels, test, keys, masks, clean = split_data()
    n, nt = v["M"].to_numpy(), test["M"].to_numpy()
    u, f = v["user_id"].to_numpy(), v["feed_id"].to_numpy()
    y = labels["target"].to_numpy()
    folds = buyer_fold(u, f, 5)

    def measured(vo, vf):
        oa, sc = scores.official_report(labels, vo, v, g, {"all": masks["all"]})
        fw, _ = scores.official_report(
            labels, vf, v, g, {k: masks[k] for k in ("early", "late")}
        )
        po = ridge.score(n, y, vo)
        pf = ridge.score(n, y, vf)
        np.testing.assert_allclose(
            [po.mean(), pf[masks["early"]].mean(), pf[masks["late"]].mean()],
            [oa["all"], fw["early"], fw["late"]],
            rtol=0,
            atol=2e-10,
        )
        return {**oa, **fw, "clean_early": float(pf[clean].mean())}, (po, pf), sc

    def compare(p, q):
        return {
            k: blend.pair(p[i][masks[k]], q[i][masks[k]], u[masks[k]], f[masks[k]])
            for i, k in enumerate(("all", "late"))
        }

    bo, bf, bt = [
        np.load(BASE / f"strict_gradient-{tag}.npy")
        for tag in ("oof", "temporal", "test")
    ]
    orig = (bo, bf, bt)
    bo, bf, bt = [ridge.zscore(a, s) for a, s in zip(orig, (n, n, nt), strict=True)]
    base, pbase, sc = measured(bo, bf)
    np.testing.assert_allclose(
        [base["all"], base["late"]],
        [0.38595891473824556, 0.3877965496463071],
        rtol=0,
        atol=2e-10,
    )
    data = {}
    tr = {}
    indiv = {}
    report = {
        "roster": json.loads((out / "roster.json").read_text()),
        "settings": json.loads((out / "fit.json").read_text()),
        "organizer": sc,
        "anchor": base,
        "fixed_weight": FIXED,
        "weight_grid": GRID,
        "arms": {},
    }
    for arm in ARMS:
        if arm == "equal":
            vo = vf = np.load(out / "val-equal.npy")
            te = np.load(out / "test-equal.npy")
        else:
            vo, vf, te = [
                np.load(out / f"{arm}-{s}.npy") for s in ("oof", "temporal", "test")
            ]
        own, parts, _ = measured(vo, vf)
        indiv[arm] = parts
        data[arm] = (vo, vf, te)
        tr[arm] = tuple(
            ridge.zscore(a, sz) for a, sz in zip(data[arm], (n, n, nt), strict=True)
        )
        xo, xf, _ = tr[arm]
        fixed, pfixed, _ = measured(
            (1 - FIXED) * bo + FIXED * xo, (1 - FIXED) * bf + FIXED * xf
        )
        report["arms"][arm] = {
            "standalone": own,
            "vs_incumbent": compare(parts, pbase),
            "fixed": fixed,
            "fixed_vs_incumbent": compare(pfixed, pbase),
        }
        print(arm, own, fixed, flush=True)
    for arm in ARMS[1:]:
        report["arms"][arm]["vs_equal"] = compare(indiv[arm], indiv["equal"])
    report["arms"]["signed"]["vs_positive"] = compare(
        indiv["signed"], indiv["positive"]
    )

    def choices(m):
        rr = m[g]
        ns = n[m]
        ys = y[rr]
        base = bf[rr]

        def ndcg(s):
            return float(ridge.score(ns, ys, s).mean())

        solo = max(ARMS, key=lambda arm: ndcg(data[arm][1][rr]))
        grid = {
            (arm, w): ndcg((1 - w) * base + w * tr[arm][1][rr])
            for arm in ARMS
            for w in GRID
        }
        arm, w = max(grid, key=grid.get)
        return {
            "solo": solo,
            "overlay": arm,
            "weight": w,
            "clean_early": grid[arm, w],
            "tuning_feeds": int(m.sum()),
        }

    def mixed(arm, w, mode):
        if w == 0:
            return orig[mode]
        return (1 - w) * (bo, bf, bt)[mode] + w * tr[arm][mode]

    chosen = choices(clean)
    cross = []
    solo = np.empty_like(bo)
    combo = np.empty_like(bo)
    fixed_solo = np.empty_like(bo)
    for k in range(5):
        cc = choices(clean & (folds != k))
        cross.append(cc)
        rr = (folds == k)[g]
        solo[rr] = data[cc["solo"]][0][rr]
        fixed_solo[rr] = mixed(cc["solo"], FIXED, 0)[rr]
        combo[rr] = mixed(cc["overlay"], cc["weight"], 0)[rr]
    w, ar, ss = chosen["weight"], chosen["overlay"], chosen["solo"]
    report["chosen_on_early"] = chosen
    report["choices_outside_each_buyer_fold"] = cross
    for tag, oof, forward, pred in (
        ("standalone", solo, data[ss][1], data[ss][2]),
        ("fixed", fixed_solo, mixed(ss, FIXED, 1), mixed(ss, FIXED, 2)),
        ("overlay", combo, mixed(ar, w, 1), mixed(ar, w, 2)),
    ):
        met, per, _ = measured(oof, forward)
        area = out / tag
        area.mkdir(exist_ok=True)
        file = publish(area, pred, keys, None if student else FROZEN[tag])
        for arr, mode in ((oof, "oof"), (forward, "temporal"), (pred, "test")):
            write_array(area / f"{mode}.npy", arr)
        report[tag] = {
            "official": met,
            "vs_strict": compare(per, pbase),
            "submission": file,
        }
        if tag == "fixed":
            report[tag]["test_vs_incumbent"] = blend.test_changes(
                pred, orig[2], np.repeat(np.arange(len(nt)), nt), nt, keys[:, 1]
            )
        if student and tag in ("standalone", "fixed"):
            first = directory(False) / tag
            if ridge.digest(first / "submission.parquet") != FROZEN[tag]:
                raise ValueError(f"Original {tag} has changed")
            po, pf, pt = (
                np.load(first / f"{mode}.npy") for mode in ("oof", "temporal", "test")
            )
            first_metrics, first_per, _ = measured(po, pf)
            report[tag]["vs_first_without_student"] = {
                "first": first_metrics,
                "paired": compare(per, first_per),
                "test": blend.test_changes(
                    pred, pt, np.repeat(np.arange(len(nt)), nt), nt, keys[:, 1]
                ),
            }
        print(tag, met, file, flush=True)
    (out / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--student", action="store_true")
    main(p.parse_args().student)
