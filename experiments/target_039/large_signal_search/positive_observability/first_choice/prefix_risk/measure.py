"""Hold first choices fixed and change only which side supplies the matched negative."""

import numpy as np

from .stage import SRC, WORK, save
from ..features import NC, ARCHIVE
from ...browsing_passes.reverse_choice.source import fit
from ....target_guided_updates.evaluate import assess, compare, official_scorer
from ....input_information.sequence_negatives.assess import hash64

GRID = (0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4)


def heads(a, native, use_nearest=False):
    hit = native[a[:, 1], :NC].astype("f8")
    up = native[a[:, 9 if use_nearest else 2], :NC].astype("f8")
    down = native[a[:, 10 if use_nearest else 3], :NC].astype("f8")
    mixed = np.where((hash64(a[:, 8].astype("u8") + 18721) % 2 == 0)[:, None], up, down)
    train = (a[:, 7] == 1) & (a[:, 6] == 0)
    rows = [x[train] for x in (hit, up, down)]
    scale = np.concatenate(rows).std(axis=0).clip(0.015)
    design = {
        "before": hit - up,
        "after": hit - down,
        "mixed": hit - mixed,
        "side": up - down,
    }
    coef = {
        k: fit(x[train] / scale, np.ones(int(train.sum()))) / scale
        for k, x in design.items()
    }
    out = {}
    for lab, mask in (
        ("single", (a[:, 7] == 2) & (a[:, 6] == 0)),
        ("later_positive", (a[:, 7] == 2) & (a[:, 6] == 1)),
    ):
        sc = {}
        for k, w in coef.items():
            row = {}
            for key, delta in design.items():
                z = delta[mask] @ w
                row[key] = dict(
                    correct=int((z > 0).sum()),
                    ties=int((z == 0).sum()),
                    pairs=len(z),
                    logloss=float(np.logaddexp(0.0, -z).mean()),
                )
            sc[k] = row
        out[lab] = sc
    coef["signal"] = coef["before"] - coef["mixed"]
    coef["control"] = coef["after"] - coef["mixed"]
    return coef, out


def main():
    a = np.load(WORK / "rows.npy")
    native = np.load(SRC / "train-features.npy", mmap_mode="r")
    z = np.load(SRC / "val-features.npy", mmap_mode="r")
    assert z.shape[1] == NC and native.shape[1] > NC
    coef, source = heads(a, native)
    nearest, source2 = heads(a, native, True)
    coef["nearest_signal"] = nearest["signal"]
    d = dict(np.load(ARCHIVE))
    f, i, b, y, off = (d[k] for k in ("f", "i", "b", "y", "off"))
    n = np.diff(off)
    mask = {k: np.repeat(d[k], n) for k in ("cal", "early", "late")}

    def center(v):
        return v - np.repeat(np.add.reduceat(v, off[:-1]) / n, n)

    def rms(v):
        return np.sqrt((np.add.reduceat(v * v, off[:-1]) / n)[d["fit"]].mean())

    names = list(coef)
    scores = z @ np.column_stack([coef[k] for k in names]).astype("f4")
    raw = {k: center(scores[:, j].astype("f8")) for j, k in enumerate(names)}
    sig_rms = {k: float(rms(v)) for k, v in raw.items()}
    rsd = rms(center(b.astype("f8")))
    # The control difference uses the scale fitted for the primary difference.
    scale = {
        k: rsd / (sig_rms["signal"] if k == "control" else sig_rms[k]) for k in raw
    }
    judge = official_scorer()
    ref = {t: assess(b[m], f[m], i[m], y[m], judge) for t, m in mask.items()}

    def rank(t, k, w, check=False):
        m = mask[t]
        sc = (b[m].astype("f8") + raw[k][m] * w * scale[k]).astype("f4")
        return assess(sc, f[m], i[m], y[m], judge if check else None)

    curves = {
        k: [
            float((rank("cal", k, w)["ndcg"] - ref["cal"]["ndcg"]).mean()) for w in GRID
        ]
        for k in raw
    }
    selected = {k: GRID[int(np.argmax(v))] for k, v in curves.items()}
    out = {}
    for t in ("early", "late"):
        r = {"base": float(ref[t]["ndcg"].mean())}
        for mode, ws in (
            ("chosen", selected),
            ("primary_weight", {k: selected["signal"] for k in raw}),
            ("fixed_eighth", {k: 1 / 8 for k in raw}),
        ):
            arms = {k: rank(t, k, w, True) for k, w in ws.items()}
            yy = y[mask[t]]
            r[mode] = {k: compare(v, ref[t], yy) for k, v in arms.items()}
            r[mode]["signal_vs_control"] = compare(arms["signal"], arms["control"], yy)
        out[t] = r
    approved = selected["signal"] > 0 and all(
        r["primary_weight"][k]["delta"] > 0
        for r in out.values()
        for k in ("signal", "signal_vs_control")
    )
    save(
        "ranking",
        dict(
            rms=sig_rms,
            source=source,
            nearest_only_source=source2,
            grid=GRID,
            cal=curves,
            selected=selected,
            waves=out,
            eligible_for_test=bool(approved),
        ),
    )
    np.savez(
        WORK / "fitted.npz",
        **coef,
        norms=np.array([scale[k] for k in names]),
        names=names,
    )
    print(
        selected,
        {t: r["chosen"]["signal"]["delta"] for t, r in out.items()},
        bool(approved),
        flush=True,
    )


if __name__ == "__main__":
    main()
