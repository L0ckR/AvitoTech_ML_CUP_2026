"""Sensitivity of the full OOF result to forbidding all same-UTC-day validation donors."""

from pathlib import Path
import numpy as np
from .. import validation
from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_gradient.select import buyer_fold
from ..dec05_native_quant_profile.features import OUT as PROFILE
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR, SOURCE, OUT as VIEWS
from ..fdx_pilot import blend
from .bank import OUT, unit
from .transfer import ARM, load, unique_users, local_estimates, direction, apply


def run():
    if (OUT / "utc-days.json").exists():
        return
    s, v, t = [load(k) for k in ("source", "val", "test")]
    fit = np.flatnonzero(s["source_fit"])
    center = s["key"][fit].mean(0)
    for data in (s, v):
        data["unitkey"] = unit(data["key"] - center)
    cov = np.load(OUT / "fisher.npy")
    inv = np.linalg.inv(cov + 0.25 * cov.trace() / len(cov) * np.eye(len(cov))).astype(
        "f4"
    )
    cov = cov.astype("f4")
    users = v["user"]
    feeds = v["feed"]
    ban = np.r_[users[v["ts"] > validation.FIT_END], t["user"]]
    eligible = np.flatnonzero(
        (v["ts"] <= validation.FIT_END) & ~np.isin(users, ban[ban > 0])
    )
    assert len(eligible) == 7492
    ix = np.arange(len(users))
    src, available, _ = local_estimates(s, unique_users(s, fit), v, ix)
    fold = buyer_fold(users, feeds, 5)
    day = v["ts"].astype("i8") // 86400
    dirs = {k: np.zeros_like(v["grad"]) for k in ARM}
    covered = np.zeros(len(ix), bool)
    for dk in np.unique(day):
        for fk in range(5):
            testrows = np.flatnonzero((day == dk) & (fold == fk))
            donor = eligible[(day[eligible] < dk) & (fold[eligible] != fk)]
            if not len(testrows) or not len(donor):
                continue
            assert v["ts"][donor].max() // 86400 < v["ts"][testrows].min() // 86400
            val, ok, _ = local_estimates(v, donor, v, testrows)
            ok &= available[testrows]
            covered[testrows] = ok
            for k in ARM:
                diff = val[k] - src[k][testrows]
                diff[~ok] = 0
                dirs[k][testrows] = direction(diff, inv, cov)
    vv, g, lab, _, _, waves, _ = split_data()
    n = v["n"]
    y = lab["target"].to_numpy()
    raw = np.load(OUT / "val-base.npy")
    core = zscore(raw, n)
    native = zscore(np.load(PROFILE / "native-val.npy"), n)
    residual = zscore(np.load(PROFILE / "baseline-val.npy"), n) - native
    st = VIEWS / "stochastic-bounded"
    anchor = (
        0.875 * zscore(np.load(ANCHOR / "oof.npy"), n)
        + 0.125 * zscore(zscore(np.load(SOURCE / "early-val.npy"), n), n)
        + 0.125 * residual
        + 0.125
        * (
            zscore(np.load(st / "log_mean_probability-val.npy"), n)
            - zscore(np.load(st / "deterministic-val.npy"), n)
        )
    )
    rep = dict(
        supported=int(covered.sum()),
        feeds=len(n),
        allowed_source=16384,
        val_max_labels=len(eligible),
        metrics={},
        paired={},
    )
    pred = {}
    for k in ("raw", *ARM):
        if k == "raw":
            base = raw
        else:
            apply("val", raw, dirs[k], n, ix, "day-" + k)
            base = np.load(OUT / f"day-{k}-val.npy")
        for mode, arr in (
            ("standalone", base),
            ("fixed", anchor + 0.125 * (zscore(base, n) - core)),
        ):
            means, sig = scores.official_report(lab, arr, vv, g, {"all": waves["all"]})
            per = score(n, y, arr)
            np.testing.assert_allclose(means["all"], per.mean(), atol=2e-10, rtol=0)
            rep["metrics"].setdefault(mode, {})[k] = means["all"]
            pred.setdefault(mode, {})[k] = per
            rep["organizer"] = sig
    for mode, c in pred.items():
        rep["paired"][mode] = {
            k: blend.pair(c["local"], c[k], users, feeds)
            for k in ("raw", "global", "shuffled")
        }
    for p in (OUT / "utc-days.json", Path(__file__).with_name("utc-days.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
