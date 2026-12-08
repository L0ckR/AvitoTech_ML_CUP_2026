"""Privileged comparison with the closest non-anchor vector on already fixed multi-positive slates."""

import json

import numpy as np

from .....target_guided_updates.evaluate import assess, compare, official_scorer
from ..infer import model_logits
from .stage import (
    ARCHIVE,
    HERE,
    SRC,
    WORK,
    Shard,
    candidate,
    neutral,
    parts,
    save,
    vectors,
)


def main():
    d = dict(np.load(ARCHIVE))
    z = np.load(WORK / "val.npz")
    old = np.load(SRC / "val.npz")
    off = d["off"]
    sz = np.diff(off)
    f, i, y, b = (d[k] for k in "fiyb")
    keys = f[off[:-1]]
    score = np.zeros((len(f), 3), "f4")
    cosine = np.full((len(sz), 2), np.nan)
    distx = cosine.copy()
    model = dict(np.load(SRC / "model.npz"))
    bank = vectors("val")
    for part in parts("val"):
        sh = Shard("val", part)
        look = np.searchsorted(keys, sh.feed)
        for loc in np.flatnonzero(old["valid"][look]):
            j = look[loc]
            lo, hi = off[j : j + 2]
            sl = slice(lo, hi)
            ids = i[sl]
            raw = slice(sh.offset[loc], sh.offset[loc + 1])
            slots = np.argsort(sh.iid[raw], kind="stable")
            np.testing.assert_array_equal(sh.iid[raw][slots], ids)
            c = candidate(sh, loc, slots, bank)
            a = old["seed"][j] - lo
            known = np.any(c["u"] != 0, axis=1)
            if not known[a]:
                continue
            lbl = z["membership"][sl]
            cands = np.flatnonzero((lbl == lbl[a]) & known & (ids != ids[a]))
            if not len(cands):
                continue
            cs = np.clip(c["u"][cands] @ c["u"][a], -1, 1)
            fn = np.mean(abs(c["pct"][cands] - c["pct"][a]), axis=1)
            dist = 0.5 * (1 - cs) * 0.5 + 0.5 * fn
            orders = [np.lexsort((ids[cands], -cs)), np.lexsort((ids[cands], dist))]
            opts = []
            cosine[j] = [cs[ord[0]] for ord in orders]
            distx[j] = [fn[ord[0]] for ord in orders]
            for order in orders:
                re = cands[order[:2]]
                opts.append((re[0], re[1] if len(re) > 1 else -1))
            used = np.unique([u for pair in opts for u in pair if u >= 0])
            assert a not in used
            ix = {u: h for h, u in enumerate(used)}
            mat = model_logits(c, used, model)
            for h, (first, second) in enumerate(opts):
                score[sl, h] = neutral(mat["real"], first, second, ix, a, len(ids))
            score[sl, 2] = neutral(mat["sham"], *opts[0], ix, a, len(ids))
    mass = json.loads((HERE.parent / "ranking.json").read_text())["observed"]
    alpha = mass["chosen"] * mass["scale"]["common"]
    signals = {
        "teacher": old["observed_real"],
        "nearest": score[:, 0],
        "joint": score[:, 1],
        "nearest_sham": score[:, 2],
        "center": z["reveal"][:, 1],
    }
    out = {"inherited_scale_times_dose": alpha, "waves": {}}
    valid = old["valid"]
    for wave in ("early", "late"):
        wavevalid = d[wave] & valid
        good = wavevalid & np.isfinite(cosine[:, 0])
        stats = {}
        for k, name in enumerate(["nearest", "joint"]):
            cc = cosine[good, k]
            stats[name] = {
                "support": len(cc),
                "wave_feeds": int(wavevalid.sum()),
                "vector_cosine_quantiles": dict(
                    zip(
                        ["p10", "p25", "p50", "p75", "p90", "p95"],
                        np.quantile(cc, [0.10, 0.25, 0.50, 0.75, 0.90, 0.95]),
                    )
                ),
                "median_l1_percentile": float(np.median(distx[good, k])),
                "count_cosine90": int(np.sum(cc >= 0.90)),
                "count_cosine95": int(np.sum(cc >= 0.95)),
            }
        for tag, use in [
            ("all", wavevalid),
            ("supported", good),
            ("cos90", good & (cosine[:, 0] >= 0.90)),
            ("cos95", good & (cosine[:, 0] >= 0.95)),
            ("joint_cos90", good & (cosine[:, 1] >= 0.90)),
            ("joint_cos95", good & (cosine[:, 1] >= 0.95)),
        ]:
            rr = np.repeat(use, sz)
            rr[old["seed"][use]] = False
            if not np.any(rr):
                stats[tag] = {"feeds": 0}
                continue
            ref = assess(b[rr], f[rr], i[rr], y[rr], official_scorer())
            predictions = {
                k: assess(
                    (b[rr].astype("f8") + alpha * s[rr]).astype("f4"),
                    f[rr],
                    i[rr],
                    y[rr],
                    official_scorer() if k == "nearest" else None,
                )
                for k, s in signals.items()
            }
            stats[tag] = {
                "feeds": int(use.sum()),
                "base_ndcg": float(ref["ndcg"].mean()),
                "corrections": {
                    k: compare(v, ref, y[rr]) for k, v in predictions.items()
                },
                "nearest_minus_teacher": float(
                    (
                        predictions["nearest"]["ndcg"] - predictions["teacher"]["ndcg"]
                    ).mean()
                ),
                "joint_minus_teacher": float(
                    (
                        predictions["joint"]["ndcg"] - predictions["teacher"]["ndcg"]
                    ).mean()
                ),
            }
        out["waves"][wave] = stats
        print(
            wave,
            stats["nearest"],
            [
                (
                    tag,
                    {
                        k: round(v["delta"], 5)
                        for k, v in stats[tag]["corrections"].items()
                    },
                )
                for tag in ["all", "cos90", "cos95"]
                if stats[tag]["feeds"]
            ],
            flush=True,
        )
    save("nearest", out)


if __name__ == "__main__":
    main()
