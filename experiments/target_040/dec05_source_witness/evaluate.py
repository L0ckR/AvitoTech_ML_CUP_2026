"""Evaluate the source-locked candidate under the official metric and mix it into existing ranks."""

import json
from types import SimpleNamespace
import numpy as np
import polars as pl
from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import bootstrap, score, zscore
from ..dec04_signal.competition import load
from ..fdx_pilot import blend, verify
from .fit import inputs, permutations, design, apply
from .roster import OUT, MODELS

CHECKPOINTS = HOST / "dec05_checkpoints"
WEIGHTS = (0.0, 0.03, 0.075, 0.15, 0.3, 0.5, 0.75, 1.0)


def predicted(split, frozen):
    f, n, y, _, z, cc, v, raw = inputs(split)
    p, m = permutations(f, n, cc, z)
    x, _ = design(f, n, z, cc, v)
    coef = {k: frozen[k] for k in ("gate", "conditional", "permuted")}
    pred = apply(z, p, frozen["convex"], frozen["identity_shuffled"], x, m, coef)
    pred["equal_raw"] = raw.mean(1)
    pred.update({k: raw[:, i] for i, k in enumerate(MODELS)})
    return f, n, y, pred


def combine(base, src, n, weight):
    if np.isscalar(weight) and weight == 0:
        return base.copy()
    if np.isscalar(weight) and weight == 1:
        return src.copy()
    return (1 - weight) * zscore(base, n) + weight * zscore(src, n)


def main():
    frozen = np.load(OUT / "frozen.npz")
    candidate = str(frozen["primary"])
    f, n, y, scores = predicted("val", frozen)
    _, _, _, g = layout("val")
    ft, _, nt, gt = layout("test")
    us, ts, fi = (f[k].to_numpy() for k in ("user_id", "timestamp", "feed_id"))
    tu = ft["user_id"].to_numpy()
    late = ts > validation.TUNE_END
    early = (ts > validation.FIT_END) & ~late
    clean = early & ~np.isin(us, us[late & (us > 0)]) & ~np.isin(us, tu[tu > 0])
    assert clean.sum() == 2052
    gid = np.where(us > 0, us, -1 - fi.astype("i8"))
    un, ix = np.unique(gid, return_inverse=True)
    fold = (np.random.default_rng(20261205).permutation(len(un)) % 5)[ix]
    keys = np.column_stack([fi[g], load("val", "cand_item_id")])
    label = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), f, g, keys
    ).select("feed_id", "target")
    np.testing.assert_array_equal(y, label["target"].to_numpy())
    official, sig = validation.organizer_scorer(C / "baseline.zip")
    r = dict(
        official_sha=sig,
        source_locked_candidate=candidate,
        standalone={},
        transfers={},
        test={},
    )

    def measures(preds, mask, comps):
        per = {}
        for k, p in preds.items():
            per[k] = score(n, y, p)[mask]
            s = official(label.with_columns(pl.Series("score", p)).filter(mask[g]))
            np.testing.assert_allclose(s["ndcg"], per[k].mean(), atol=1.0e-10, rtol=0.0)
            assert s["groups"] == int(mask.sum())
        report = dict(ndcg={k: float(v.mean()) for k, v in per.items()}, paired={})
        for a, b in comps:
            d = per[a] - per[b]
            report["paired"][f"{a}_vs_{b}"] = dict(
                delta=float(d.mean()), ci95=bootstrap(d, us[mask], fi[mask], 55481)
            )
        return report

    waves = [("all", np.full(len(n), True)), ("early", early), ("late", late)]
    main_candidates = dict(scores)
    main_candidates["source_chosen"] = scores[candidate]
    for tag, mask in waves:
        r["standalone"][tag] = measures(
            main_candidates,
            mask,
            [
                ("convex", "equal"),
                ("convex", "identity_shuffled"),
                ("conditional", "convex"),
                ("conditional", "permuted"),
                ("source_chosen", "rich_swa"),
                ("source_chosen", "equal"),
            ],
        )
        print("standalone", tag, r["standalone"][tag]["ndcg"], flush=True)
    np.save(OUT / "chosen-val.npy", scores[candidate])
    np.save(OUT / "conditional-val.npy", scores["conditional"])
    results = {}
    for tag in ("strict_gradient", "historical_gradient"):
        parents = {
            k: np.load(CHECKPOINTS / f"{tag}-{k}.npy") for k in ("oof", "temporal")
        }
        picked = {}
        for arm in dict.fromkeys(("equal", "convex", "conditional", candidate)):
            src = scores[arm]
            all_weights = {}
            all_scores = np.stack(
                [score(n, y, combine(parents["temporal"], src, n, w)) for w in WEIGHTS]
            )
            for k in range(-1, 5):
                allowed = clean if k < 0 else clean & (fold != k)
                q = all_scores[:, allowed].mean(1)
                all_weights[k] = WEIGHTS[np.argmax(q)]
            pp = {k: p.copy() for k, p in parents.items()}
            pp["temporal"] = combine(parents["temporal"], src, n, all_weights[-1])
            for w in set(list(all_weights.values())):
                rows = np.isin(fold, [k for k in range(5) if all_weights[k] == w])[g]
                pp["oof"][rows] = combine(parents["oof"], src, n, w)[rows]
            picked[arm] = (all_weights, pp)
        ptr = OUT / tag
        ptr.mkdir(exist_ok=True, parents=True)
        info = dict(
            base=str(CHECKPOINTS / f"{tag}-test.npy"),
            weights={
                k: {str(a): v for a, v in w.items()} for k, (w, _) in picked.items()
            },
            waves={},
        )
        for wave, mask in waves:
            stage = "oof" if wave == "all" else "temporal"
            m = {
                "base": parents[stage],
                **{k: v[stage] for k, (_, v) in picked.items()},
            }
            m["source_chosen"] = m[candidate]
            info["waves"][wave] = measures(
                m,
                mask,
                [
                    ("source_chosen", "base"),
                    ("source_chosen", "equal"),
                    ("conditional", "convex"),
                ],
            )
            print(tag, wave, info["waves"][wave]["ndcg"], flush=True)
            if wave != "early":
                np.save(ptr / (stage + "-val.npy"), m[candidate])
        r["transfers"][tag] = info
        results[tag] = picked[candidate][0][-1]
    (OUT / "official-val.json").write_text(json.dumps(r, indent=2) + "\n")
    del scores, main_candidates, picked
    _, nt, _, t = predicted("test", frozen)
    keys = np.column_stack([ft["feed_id"].to_numpy()[gt], load("test", "cand_item_id")])
    p = t[candidate]
    np.save(OUT / "chosen-test.npy", p)
    np.save(OUT / "conditional-test.npy", t["conditional"])
    r["test"]["standalone"] = blend.serialize_submission(
        OUT / "submission-source.parquet", p, keys, blend.TEMPLATE
    )
    for tag, w in results.items():
        q = combine(np.load(CHECKPOINTS / f"{tag}-test.npy"), p, nt, w)
        np.save(OUT / tag / "test.npy", q)
        r["test"][tag] = blend.serialize_submission(
            OUT / tag / "submission.parquet", q, keys, blend.TEMPLATE
        )
    (OUT / "official.json").write_text(json.dumps(r, indent=2) + "\n")
    print(r["test"], flush=True)


if __name__ == "__main__":
    main()
