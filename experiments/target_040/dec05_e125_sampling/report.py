"""Select policies on a forward wave and compare fixed contenders on the official full roster."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from avito_ranker.metrics import ndcg_per_feed

from ..dec04_ensemble.mixer import layout
from ..dec04_stack.scores import official_report
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify
from .run import CHECKPOINT, CURRENT, HOST, OUT, SCHEMES, commit_json

WEIGHTS = (0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0)
NAMES = ("strict_gradient", "historical_gradient")


def evaluate(info, matched):
    t, off, n, g = layout("val")
    u = t["user_id"].to_numpy()
    f = t["feed_id"].to_numpy()
    keys = np.column_stack([f[g], np.load(blend.FLAT / "val/cand_item_id.npy")])
    raw = blend.TEMPLATE.parent
    lab = verify.validation_frame(SimpleNamespace(flat=blend.FLAT, raw=raw), t, g, keys)
    y = lab["target"].to_numpy()
    masks = {
        k: v for k, v in blend.wave_masks(t).items() if k in ("all", "early", "late")
    }
    early = masks["early"]
    e = early[g]
    ns = n[early]
    offs = ns.cumsum() - ns
    old = HOST / "dec04_neural/e125-density/density-covis"
    files = {
        "ep2": CHECKPOINT.parent / "source-val.npy",
        "previous_density_covis": old / "source-val.npy",
        **{s: OUT / s / "val.npy" for s in SCHEMES},
    }
    s = {name: np.load(path) for name, path in files.items()}
    early_levels = {
        key: float(ndcg_per_feed(v[e], y[e], offs, ns).mean()) for key, v in s.items()
    }
    best = max(early_levels, key=early_levels.get)
    early_decisions = {}
    frozen = {}
    controls = {}
    score_hashes = {}
    normalized = {name: normalize(s[name], n) for name in SCHEMES}
    for tag in NAMES:
        files = {
            role: CURRENT / f"{tag}-{role}.npy" for role in ("temporal", "oof", "test")
        }
        hashes = {k: blend.sha256(file) for k, file in files.items()}
        ao = normalize(np.load(files["oof"]), n)
        at = normalize(np.load(files["temporal"]), n)
        score_hashes[tag] = hashes
        controls[tag] = (ao, at, files["test"])
        grids = {}
        selections = {}
        for scheme in SCHEMES:
            vals = [
                float(
                    ndcg_per_feed(
                        (1 - w) * at[e] + w * normalized[scheme][e], y[e], offs, ns
                    ).mean()
                )
                for w in WEIGHTS
            ]
            j = int(np.argmax(vals))
            grids[scheme] = vals
            selections[scheme] = (vals[j], WEIGHTS[j])
        chosen = max(selections, key=lambda k: selections[k][0])
        w = selections[chosen][1]
        early_decisions[tag] = {
            "weights": WEIGHTS,
            "curves": grids,
            "best": chosen,
            "weight": w,
            "arm_weights": {k: v[1] for k, v in selections.items()},
            "baseline": grids[chosen][0],
        }
        frozen[tag] = (chosen, w)
    plan = {
        "solo": best,
        "single_early_ndcg": early_levels,
        "ensembles": early_decisions,
        "frozen_ensemble_sha256": score_hashes,
        "forward_early_slates": int(early.sum()),
        "sources": "common20 only for ranking models and bounded feature generation; historical ensemble includes full-source models",
    }
    commit_json(OUT / "early-selection.json", plan)
    print("locked early selection", best, early_levels, frozen, flush=True)
    per = {name: ndcg_per_feed(v, y, off, n) for name, v in s.items()}
    results = {}
    groups = {}
    for name, v in s.items():
        results[name], sig = official_report(lab, v, t, g, masks)
        for wave, m in masks.items():
            np.testing.assert_allclose(
                results[name][wave], per[name][m].mean(), rtol=0, atol=1e-10
            )
    for wave, m in masks.items():
        for group, mask in (
            ("all", m),
            ("short", m & (n <= 128)),
            ("long", m & (n > 128)),
        ):
            groups[f"{wave}_{group}"] = {
                "feeds": int(mask.sum()),
                "ndcg": {key: float(p[mask].mean()) for key, p in per.items()},
                "paired_vs_crop": {
                    key: blend.pair(per[key][mask], per["crop"][mask], u[mask], f[mask])
                    for key in ("inverse", "whole")
                },
            }
    tt, _, tn, tg = layout("test")
    tk = np.column_stack(
        [tt["feed_id"].to_numpy()[tg], np.load(blend.FLAT / "test/cand_item_id.npy")]
    )
    export = {}
    if best in SCHEMES:
        export["solo"] = blend.serialize_submission(
            OUT / "submission-solo.parquet",
            np.load(OUT / best / "test.npy"),
            tk,
            blend.TEMPLATE,
        )
    ensemble = {}
    for tag, (chosen, w) in frozen.items():
        ao, at, testpath = controls[tag]
        report = {}
        for name in SCHEMES:
            weight = early_decisions[tag]["arm_weights"][name]
            z = normalized[name]
            if name == "crop":
                crop_o = (1 - weight) * ao + weight * z
                crop_t = (1 - weight) * at + weight * z
            oof = (1 - weight) * ao + weight * z
            time = (1 - weight) * at + weight * z
            stats = {}
            for k, values, control, crop, mask in (
                ("oof", oof, ao, crop_o, masks["all"]),
                ("late", time, at, crop_t, masks["late"]),
            ):
                current = ndcg_per_feed(values, y, off, n)[mask]
                baseline = ndcg_per_feed(control, y, off, n)[mask]
                c = ndcg_per_feed(crop, y, off, n)[mask]
                stats[k] = {
                    "anchor": float(baseline.mean()),
                    "ndcg": float(current.mean()),
                    "paired_vs_anchor": blend.pair(current, baseline, u[mask], f[mask]),
                    "paired_vs_matched_crop": blend.pair(current, c, u[mask], f[mask]),
                }
            report[name] = stats
        ensemble[tag] = report
        if w > 0:
            z = normalized[chosen]
            np.save(OUT / f"{tag}-oof.npy", (1 - w) * ao + w * z)
            np.save(OUT / f"{tag}-temporal.npy", (1 - w) * at + w * z)
            result = (1 - w) * normalize(np.load(testpath), tn) + w * normalize(
                np.load(OUT / chosen / "test.npy"), tn
            )
            np.save(OUT / f"{tag}-test.npy", result)
            export[tag] = blend.serialize_submission(
                OUT / f"submission-{tag}.parquet", result, tk, blend.TEMPLATE
            )
    r = {
        "protocol": info,
        "all_arm_init_sha256": matched[0],
        "all_arm_aux_candidate_rows_sha256": matched[1],
        "all_arm_fallback_batches": matched[2],
        "selection": plan,
        "official": sig,
        "solo": results,
        "diagnostics": groups,
        "ensembles": ensemble,
        "files": export,
    }
    commit_json(OUT / "results.json", r)
    commit_json(Path(__file__).with_name("results.json"), r)
    commit_json(
        OUT / "complete.json",
        {
            "result": str(OUT / "results.json"),
            "sha256": blend.sha256(OUT / "results.json"),
            "solo": best,
            "ensembles": frozen,
        },
    )
    print("verified", best, results, export, flush=True)
