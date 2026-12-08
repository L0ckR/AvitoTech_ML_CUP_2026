"""Protected full-list transfer and strictly later source diagnostics with equal slate weights."""

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import ordinal
from experiments.target_039.learner.fit import FIT_END, OOF, R02, SEEDS, TUNE_END

from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import (
    assess,
    compare,
    components,
    official_scorer,
)
from .fit import ARMS, VAL
from .stage import WORK, dump

DOSE = [0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4]


def source():
    scores = np.load(WORK / "hold-scores.npy")
    d = dict(np.load(WORK / "hold.npz"))
    idx = np.arange(len(d["status"]))
    f = np.repeat(d["meta"][:, 4], d["meta"][:, 2])
    si = np.argsort(f, kind="stable")
    rec = {}
    for j, arm in enumerate(ARMS):
        for kind, s in [
            ("direct", scores[:, j]),
            ("minus_normal", scores[:, j] - scores[:, 0]),
        ]:
            win = []
            n = 0
            for a, b in zip(d["offset"][:-1], d["offset"][1:]):
                st = d["status"][a:b]
                if not ((st == 1).any() and (st == 2).any()):
                    continue
                pick = s[a:b][st == 1][:, None] - s[a:b][st == 2]
                win.append(np.mean((pick > 0) + 0.5 * (pick == 0)))
                n += pick.size
            rec[f"{arm}/{kind}"] = {
                "confirmed_absent_comparison_feeds": len(win),
                "pair_combinations": n,
                "confirmed_above_absent": float(np.mean(win)),
            }
        pred = assess(scores[si, j].astype("f4"), f[si], idx[si], d["target"][si])
        rec[f"{arm}/direct"]["all_aligned_original_target_ndcg"] = float(
            np.mean(pred["ndcg"])
        )
    return rec


def pure_r02(f, i, t, y):
    old = t <= FIT_END
    out = np.empty(len(f), dtype="f8")
    for segment in [old, ~old]:
        keys = pl.DataFrame(
            {"feed_id": f[segment], "item_id": i[segment], "target": y[segment]}
        )
        pre = bool(np.array_equal(segment, old))
        stack = []
        for seed in SEEDS:
            pp = (
                OOF / f"oof_nn_seed-{seed}.parquet"
                if pre
                else R02 / f"seed-{seed}/validation_predictions.parquet"
            )
            other = pl.read_parquet(pp).sort("feed_id", "item_id")
            assert keys.equals(other.select(keys.columns).cast(keys.schema))
            stack.append(other["score"].to_numpy())
        subf = f[segment]
        subi = i[segment]
        avg = np.mean(np.stack(stack).astype("f8"), axis=0)
        r = ordinal(
            subf, subi, np.mean([ordinal(subf, subi, v) for v in stack], axis=0)
        )
        if not pre:
            archive = pl.read_parquet(R02 / "ensemble-validation.parquet").sort(
                "feed_id", "item_id"
            )
            assert keys.equals(archive.select(keys.columns).cast(keys.schema))
            np.testing.assert_array_equal(r, archive["score"].to_numpy())
        rank_order = np.lexsort((r, subf))
        logit_order = np.lexsort((avg, subf))
        z = np.empty_like(avg)
        z[rank_order] = avg[logit_order]
        # Use enough float32 distance to preserve archived ordinal order for exact logit ties.
        starts, sizes = components(subf)
        z[rank_order] += (np.arange(len(z)) - np.repeat(starts, sizes)) * 3e-7
        np.testing.assert_array_equal(ordinal(subf, subi, z.astype("f4")), r)
        out[segment] = z.astype("f4")
    return out.astype("f4")


def transfer(data, b, old, p, tag):
    f, i, y, t = (data[k] for k in "fiyt")
    st, sizes = components(f)
    cal = data["prior"]
    early = (t > FIT_END) & (t <= TUNE_END)
    late = t > TUNE_END
    assert tuple(int(mask[st].sum()) for mask in [old, cal, early, late]) == (
        5006,
        2524,
        2069,
        4811,
    )

    def center(z):
        return z - np.repeat(np.add.reduceat(z, st) / sizes, sizes)

    bf = center(b.astype("f8"))
    weights = (1 / np.repeat(sizes, sizes)[old]) / int(old[st].sum())
    basevar = float(weights @ (bf[old] ** 2))
    scal = {}
    corr = {}
    for j in range(1, 5):
        raw = center(p[:, j] - p[:, 0])
        slope = float((weights * bf[old]) @ raw[old] / basevar)
        res = raw - slope * bf
        rms = float(np.sqrt(weights @ (res[old] ** 2)))
        scal[ARMS[j]] = {"slope": slope, "rms_before_scale": rms}
        factor = (
            np.sqrt(basevar)
            / scal["real_mixed" if j >= 3 else "real"]["rms_before_scale"]
        )
        corr[ARMS[j]] = res * factor
    result = {
        "arms": {},
        "grid": DOSE,
        "rms_base": np.sqrt(basevar),
        "old_residual_scaling": scal,
    }

    def score(mask, zz, amp, judge=False):
        new = (
            b[mask] if not amp else (b[mask].astype("f8") + amp * zz[mask]).astype("f4")
        )
        return assess(
            new, f[mask], i[mask], y[mask], official_scorer() if judge else None
        )

    refs = {
        name: score(mask, bf, 0, True)
        for name, mask in [("cal", cal), ("early", early), ("late", late)]
    }
    result["base_ndcg"] = {k: float(a["ndcg"].mean()) for k, a in refs.items()}
    for real, sham in [("real", "sham"), ("real_mixed", "sham_mixed")]:
        zz = {
            "real_minus_normal": corr[real],
            "sham_minus_normal": corr[sham],
            "real_minus_sham": corr[real] - corr[sham],
        }
        grid = {
            k: [
                float((score(cal, v, a)["ndcg"] - refs["cal"]["ndcg"]).mean())
                for a in DOSE
            ]
            for k, v in zz.items()
        }
        fixed = DOSE[int(np.argmax(grid["real_minus_normal"]))]
        rr = {"calibration": grid, "fixed": fixed, "waves": {}}
        for wave, mask in [("early", early), ("late", late)]:
            row = {}
            for label, a in [("selected", fixed), ("one_eighth", 0.125)]:
                row[label] = {
                    k: compare(score(mask, v, a), refs[wave], y[mask])
                    for k, v in zz.items()
                }
            rr["waves"][wave] = row
        result["arms"][real] = rr
    print(
        tag,
        result["base_ndcg"],
        [
            (
                k,
                rr["fixed"],
                [
                    rr["waves"][v]["selected"]["real_minus_normal"]["delta"]
                    for v in ["early", "late"]
                ],
            )
            for k, rr in result["arms"].items()
        ],
        flush=True,
    )
    return result


def run():
    data, pub, old, _ = make_baseline()
    f, i, t, y = (data[k] for k in "fity")
    keys = pl.read_parquet(VAL / "val-keys.parquet")
    np.testing.assert_array_equal(keys["feed_id"].to_numpy(), f)
    np.testing.assert_array_equal(keys["item_id"].to_numpy(), i)
    p = np.load(WORK / "val-scores.npy")
    assert p.shape == (len(f), len(ARMS)) and np.isfinite(p).all()
    result = {
        "hold": source(),
        "public": transfer(data, pub, old, p, "public"),
        "r02": transfer(data, pure_r02(f, i, t, y), old, p, "r02"),
    }
    dump("evaluation", result)


if __name__ == "__main__":
    run()
