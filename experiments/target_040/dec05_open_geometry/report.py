"""Buyer-disjoint forward selection and out-of-fold weights on the two locked ensembles."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from avito_ranker.data.flatten import read_feeds
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.finetune import check_folds, user_folds

from ..dec04_ensemble.mixer import layout
from ..dec04_stack.scores import official_report
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify
from .data import HOST, OUT
from .model import NAMES, predict

WEIGHTS = (0.0, 0.03125, 0.0625, 0.125, 0.25, 0.5)
FILES = {
    "strict_cohort": (
        HOST / "dec04_native/panel-density160/covis/comparison",
        "strict_gradient",
    ),
    "historical": (HOST / "dec05_gradient/e125", "historical"),
}


def mix(anchor, parent, key):
    arm, mode, w = key
    if w == 0:
        return anchor
    if mode == "direct":
        return (1 - w) * anchor + w * parent[arm]
    return anchor + w * (parent[arm] - parent[mode])


def best_rule(grid, feed_mask):
    return max(grid, key=lambda rule: grid[rule][feed_mask].mean())


def evaluate(destination=OUT, test_writer=None):
    t, off, n, g = layout("val")
    u = t["user_id"].to_numpy()
    f = t["feed_id"].to_numpy()
    keys = np.column_stack([f[g], np.load(blend.FLAT / "val/cand_item_id.npy")])
    lab = verify.validation_frame(
        SimpleNamespace(flat=blend.FLAT, raw=blend.TEMPLATE.parent), t, g, keys
    )
    y = lab["target"].to_numpy()
    m = {k: v for k, v in blend.wave_masks(t).items() if k in ("all", "early", "late")}
    test_users = read_feeds("test")["user_id"].to_numpy()
    banned = np.union1d(test_users[test_users > 0], u[m["late"] & (u > 0)])
    eligible = m["early"] & ~np.isin(u, banned)
    assert eligible.sum() == 2052
    folds = user_folds(u, 5)
    check_folds(u, folds)
    hold = [np.isin(np.arange(len(n)), idx) for _, idx in folds]
    ne = n[eligible]
    oe = ne.cumsum() - ne
    rows = eligible[g]
    xt = np.load(destination / "val.npy")
    zs = {k: normalize(xt[:, j], n) for j, k in enumerate(NAMES)}
    ep = {k: v[rows] for k, v in zs.items()}
    candidates = {
        k: [(k, "direct", 0.0)]
        + [
            (k, mode, w)
            for mode in (
                ("direct",)
                if k == "cosine"
                else ("direct", "cosine")
                if k == "click"
                else ("direct", "cosine", "click")
            )
            for w in WEIGHTS[1:]
        ]
        for k in NAMES
    }
    configs = {}
    decisions = {}
    mixed = {}
    solo = {}
    base_full = {}
    for tag, (folder, prefix) in FILES.items():
        paths = {s: folder / f"{prefix}-{s}.npy" for s in ("temporal", "oof", "test")}
        at = normalize(np.load(paths["temporal"]), n)
        ao = normalize(np.load(paths["oof"]), n)
        a = at[rows]
        base_full[tag] = (at, ao)
        stats = {
            k: {
                rule: ndcg_per_feed(mix(a, ep, rule), y[rows], oe, ne)
                for rule in candidates[k]
            }
            for k in NAMES
        }

        selected = {k: best_rule(stats[k], np.ones(len(ne), bool)) for k in NAMES}
        earliest = {k: float(stats[k][v].mean()) for k, v in selected.items()}
        win = max(earliest, key=earliest.get)
        best_control = max(("cosine", "click", "shuffled"), key=earliest.get)
        passed = (
            win == "open"
            and selected["open"][2] > 0
            and earliest["open"] > earliest[best_control] + 1e-10
        )
        cfg = {k: [best_rule(stats[k], ~h[eligible]) for h in hold] for k in NAMES}
        decisions[tag] = {
            "early_levels": earliest,
            "forward_rules": selected,
            "fold_rules": cfg,
            "early_winner": win,
            "control": best_control,
            "passed": passed,
            "anchor_sha256": {k: blend.sha256(v) for k, v in paths.items()},
            "open_minus_control_early": blend.pair(
                stats["open"][selected["open"]],
                stats[best_control][selected[best_control]],
                u[eligible],
                f[eligible],
            ),
        }
        configs[tag] = (selected, cfg)
    (destination / "early-selection.json").write_text(
        json.dumps(decisions, indent=2) + "\n"
    )
    print(
        "registered: ",
        {
            k: (v["early_winner"], v["early_levels"], v["passed"])
            for k, v in decisions.items()
        },
        flush=True,
    )
    per = {k: ndcg_per_feed(xt[:, j], y, off, n) for j, k in enumerate(NAMES)}
    for j, k in enumerate(NAMES):
        solo[k], sig = official_report(lab, xt[:, j], t, g, m)
        for w, mask in m.items():
            np.testing.assert_allclose(
                solo[k][w], per[k][mask].mean(), atol=1e-10, rtol=0
            )
    solos = {
        k: {
            w: blend.pair(per["open"][mask], per[k][mask], u[mask], f[mask])
            for w, mask in m.items()
        }
        for k in ("cosine", "click", "shuffled")
    }
    for tag, (selected, fold_configs) in configs.items():
        at, ao = base_full[tag]
        table = {}
        col = {}
        for k in NAMES:
            time = mix(at, zs, selected[k])
            oo = ao.copy()
            for hi, mask in enumerate(hold):
                take = mask[g]
                rule = fold_configs[k][hi]
                if rule[2]:
                    oo[take] = mix(
                        ao[take], {key: v[take] for key, v in zs.items()}, rule
                    )
            col[k] = (ndcg_per_feed(oo, y, off, n), ndcg_per_feed(time, y, off, n))
            stats = {}
            if k == "open" and decisions[tag]["passed"]:
                np.save(destination / f"{tag}-oof.npy", oo)
                np.save(destination / f"{tag}-temporal.npy", time)
            for i, (name, control, mask) in enumerate(
                (("oof", ao, m["all"]), ("late", at, m["late"]))
            ):
                current = col[k][i][mask]
                ref = ndcg_per_feed(control, y, off, n)[mask]
                stats[name] = {
                    "ndcg": float(current.mean()),
                    "baseline": float(ref.mean()),
                    "paired": blend.pair(current, ref, u[mask], f[mask]),
                }
            table[k] = stats
        for k in ("click", "shuffled"):
            table["open"]["vs_" + k] = {
                w: blend.pair(col["open"][i][mask], col[k][i][mask], u[mask], f[mask])
                for i, (w, mask) in enumerate((("oof", m["all"]), ("late", m["late"])))
            }
        mixed[tag] = table
    result = {
        "protocol": json.loads((OUT / "data.json").read_text()),
        "fit": json.loads((OUT / "fit.json").read_text()),
        "held_source": json.loads((OUT / "held-source.json").read_text()),
        "early_selection": decisions,
        "eligible_forward": int(eligible.sum()),
        "official": sig,
        "solo": solo,
        "solo_open_minus": solos,
        "ensembles": mixed,
        "files": {},
    }
    if any(v["passed"] for v in decisions.values()):
        if test_writer is not None:
            test_writer()
        elif not (destination / "test.npy").exists():
            predict("test")
        raw = np.load(destination / "test.npy")
        te, _, nt, tg = layout("test")
        tk = np.column_stack(
            [
                te["feed_id"].to_numpy()[tg],
                np.load(blend.FLAT / "test/cand_item_id.npy"),
            ]
        )
        ts = {k: normalize(raw[:, j], nt) for j, k in enumerate(NAMES)}
        for tag, (folder, prefix) in FILES.items():
            if not decisions[tag]["passed"]:
                continue
            v = mix(
                normalize(np.load(folder / f"{prefix}-test.npy"), nt),
                ts,
                configs[tag][0]["open"],
            )
            np.save(destination / f"{tag}-test.npy", v)
            result["files"][tag] = blend.serialize_submission(
                destination / f"submission-{tag}.parquet", v, tk, blend.TEMPLATE
            )
    doc = json.dumps(result, indent=2) + "\n"
    (destination / "results.json").write_text(doc)
    Path(__file__).with_name(
        "results.json" if destination == OUT else "within-results.json"
    ).write_text(doc)
    print(
        "results",
        solo,
        {
            t: {w: rr["open"][w]["ndcg"] for w in ("oof", "late")}
            for t, rr in mixed.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    evaluate()
