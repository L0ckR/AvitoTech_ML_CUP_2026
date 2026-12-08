"""Match observed first choices in opposing slot directions using the training snapshots."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..data.pairs import WORK as PAIRS
from ....input_information.sequence_negatives.choice_pilot.data import (
    NF,
    NSTATIC,
    Shard,
    get_features,
    hash64,
    parts,
    pre_cut_buyers,
    vectors,
)
from ...data.stage import CUT

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-reverse-choice")
ARMS = ("real", "item", "sham")


def save(name, obj):
    (HERE / (name + ".json")).write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )


def match(p, split):
    low = np.minimum(p["left_position"], p["right_position"])
    high = np.maximum(p["left_position"], p["right_position"])
    backwards = p["left_position"] > p["right_position"]
    eligible = (
        (p["split"] == split)
        & (p["left_target"] == 1)
        & (p["right_target"] == 1)
        & (p["left_event_slot"] - p["right_event_slot"] == 1)
        & (p["left_type"] == p["right_type"])
        & (p["left_source"] == p["right_source"])
        & (p["left_item"] != p["right_item"])
        & (high > low)
    )
    rows = np.flatnonzero(eligible)
    key = hash64(
        (p["feed"].astype("u8") << np.uint64(32)) + p["left_item"].astype("u8") + 919
    )
    order = rows[np.lexsort((key[rows], ~backwards[rows], p["uid"][rows]))]
    selected = order[np.r_[True, np.diff(p["uid"][order]) != 0]]
    axes = np.stack(
        (
            np.digitize(low, [3, 10, 25, 60, 120]),
            np.digitize(high - low, [2, 5, 12, 30, 80]),
            p["left_cat"] == p["right_cat"],
            p["left_type"],
            p["left_source"],
        ),
        axis=1,
    )
    controls = defaultdict(list)
    for j in selected[~backwards[selected]]:
        controls[tuple(axes[j])].append(j)
    pools = {k: np.array(v) for k, v in controls.items()}
    rev = selected[backwards[selected]]
    matched = []
    for j in rev[np.argsort(key[rev])]:
        cell = tuple(axes[j])
        if cell not in pools or not len(pools[cell]):
            continue
        pool = pools[cell]
        distance = abs(low[j] - low[pool]) + abs(high[j] - high[pool])
        which = int(distance.argmin())
        matched.append((j, int(pool[which])))
        pool[which] = pool[-1]
        pools[cell] = pool[:-1]
    paired = np.array(matched)
    np.testing.assert_array_equal(axes[paired[:, 0]], axes[paired[:, 1]])
    assert len(np.unique(p["uid"][paired])) == paired.size
    return paired, dict(
        eligible=int(eligible.sum()),
        backward=int(np.sum(eligible & backwards)),
        buyers=len(selected),
        backward_buyers=len(rev),
        blocks=len(paired),
        median_slot_difference=float(
            np.median(abs(high[paired[:, 0]] - high[paired[:, 1]]))
        ),
    )


def extract(p, idx, bank):
    ids = idx.reshape(-1)
    x = np.empty((len(ids), 2, NF), "f4")
    for part in np.unique(p["part"][ids]):
        sh = Shard("train", part)
        for j in np.flatnonzero(p["part"][ids] == part):
            r = ids[j]
            g = p["menu"][r]
            assert sh.uid[g] == p["uid"][r] and sh.feed[g] == p["feed"][r]
            slots = np.array([p["left_slot"][r], p["right_slot"][r]])
            rows = sh.offset[g] + slots
            assert np.all(sh.target[rows] == 1)
            np.testing.assert_array_equal(
                sh.pos[rows], [p["left_position"][r], p["right_position"][r]]
            )
            np.testing.assert_array_equal(
                sh.iid[rows], [p["left_item"][r], p["right_item"][r]]
            )
            x[j] = get_features(sh, g, slots[np.argsort(sh.pos[rows])], bank)[0]
    return x


def fit(diff, sign):
    def obj(coef):
        z = sign * (diff @ coef)
        loss = np.logaddexp(0.0, -z).mean() + 0.05 * (coef @ coef)
        grad = ((-sign * expit(-z)) / len(sign)) @ diff + 0.1 * coef
        return loss, grad

    res = minimize(
        obj,
        np.zeros(diff.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-13, "gtol": 1e-9},
    )
    assert res.success
    return res.x


def main():
    WORK.mkdir(exist_ok=True)
    p = dict(np.load(PAIRS / "pairs.npz"))
    bank = vectors("train")
    source = {}
    for tag, number in (("fit", 1), ("hold", 2)):
        pairs, info = match(p, number)
        source[tag] = info
        uid = p["uid"][pairs]
        if tag == "fit":
            assert np.all((p["t0"] + p["gap"])[pairs] < CUT)
        else:
            assert (
                np.all(p["t0"][pairs] >= CUT)
                and not np.intersect1d(uid, pre_cut_buyers()).size
            )
        for split in ("val", "test"):
            assert not np.intersect1d(
                uid, np.concatenate([Shard(split, n).uid for n in parts(split)])
            ).size
        x = extract(p, pairs, bank)
        sign = np.tile([-1.0, 1.0], len(pairs))
        assert np.array_equal(
            p["left_position"][pairs.ravel()] < p["right_position"][pairs.ravel()],
            sign > 0,
        )
        same = p["left_cat"][pairs.ravel()] == p["right_cat"][pairs.ravel()]
        np.savez(WORK / (tag + ".npz"), pairs=pairs, uid=uid, x=x, sign=sign, same=same)
        print(tag, info, flush=True)
    train = np.load(WORK / "fit.npz")
    hold = np.load(WORK / "hold.npz")
    assert not np.intersect1d(train["uid"], hold["uid"]).size
    scale = train["x"].reshape(-1, NF).std(axis=0, dtype="f8").clip(0.001)

    def diff(d):
        return (d["x"][:, 0] - d["x"][:, 1]).astype("f8") / scale

    dt, dh = diff(train), diff(hold)
    random_sign = np.repeat(
        np.random.default_rng(704325).choice([-1.0, 1.0], len(train["pairs"])), 2
    )
    weights = {}
    for name in ARMS:
        count = NSTATIC if name == "item" else NF
        sign = train["sign"] * (random_sign if name == "sham" else 1.0)
        coef = np.zeros(NF)
        coef[:count] = fit(dt[:, :count], sign)
        weights[name] = coef / scale
        dhat = (dh @ coef) * hold["sign"]
        source[name] = {}
        for lab, mask in (
            ("all", np.ones(len(dhat), bool)),
            ("first_upper", hold["sign"] > 0),
            ("first_lower", hold["sign"] < 0),
            ("same_category", hold["same"]),
        ):
            source[name][lab] = dict(
                n=int(mask.sum()),
                correct=int((dhat[mask] > 0).sum()),
                ties=int((dhat[mask] == 0).sum()),
                loss=float(np.logaddexp(0, -dhat[mask]).mean()),
            )
    np.savez(WORK / "weights.npz", **weights)
    save("source", source)


if __name__ == "__main__":
    main()
