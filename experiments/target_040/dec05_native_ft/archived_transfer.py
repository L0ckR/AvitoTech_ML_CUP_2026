"""Test a predetermined one-eighth contribution from the bounded native fine-tune to the historical ensemble."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.finetune import user_folds

from ..dec04_ensemble.mixer import layout
from ..dec04_stack.scores import official_report
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import json_out
from ..fdx_pilot import blend, verify
from ..fdx_pilot.adapt import temporal_split
from .run import HOST, ROOT

ARCHIVE = HOST / "dec05_gradient/e125"
WEIGHT = 0.125


def combine(path, source, finetuned, sizes):
    a = normalize(np.load(path, mmap_mode="r"), sizes)
    p = normalize(source, sizes)
    ft = normalize(finetuned, sizes)
    return {
        "historical": a,
        "source": (1 - WEIGHT) * a + WEIGHT * p,
        "ft": (1 - WEIGHT) * a + WEIGHT * ft,
        "increment": a + WEIGHT * (ft - p),
    }


def main(tag):
    folder = ROOT / tag
    meta, off, n, g = layout("val")
    test, _, nt, gt = layout("test")
    u, f = meta["user_id"].to_numpy(), meta["feed_id"].to_numpy()
    test_u = test["user_id"].to_numpy()
    _, _, waves = temporal_split()
    early = (
        waves["early"]
        & ~np.isin(u, test_u[test_u > 0])
        & ~np.isin(u, u[waves["late"] & (u > 0)])
    )
    assert early.sum() == 2052
    tk = np.column_stack(
        [test["feed_id"].to_numpy()[gt], np.load(blend.FLAT / "test/cand_item_id.npy")]
    )
    lab = verify.validation_frame(
        SimpleNamespace(flat=blend.FLAT, raw=blend.TEMPLATE.parent),
        meta,
        g,
        np.column_stack([f[g], np.load(blend.FLAT / "val/cand_item_id.npy")]),
    )
    y = lab["target"].to_numpy()
    folds = user_folds(u, 5)
    control = np.full(len(g), np.nan, "f4")
    full_report = json.loads((folder / "results.json").read_text())
    for j, (_, ids) in enumerate(folds):
        root = folder / f"fold{j}"
        receipt = json.loads((root / "complete.json").read_text())
        assert receipt["parent_sha256"] == full_report["protocol"]["model_sha256"]
        path = root / receipt["device"] / "oof-parent.npy"
        assert blend.sha256(path) == receipt["files"][path.name]
        control[np.isin(np.arange(len(n)), ids)[g]] = np.load(path)
    assert np.isfinite(control).all()

    forward = combine(
        ARCHIVE / "historical-temporal.npy",
        np.load(folder / "forward/parent-val.npy"),
        np.load(folder / "temporal-val.npy"),
        n,
    )
    oof = combine(
        ARCHIVE / "historical-oof.npy", control, np.load(folder / "oof-val.npy"), n
    )
    forward_per = {name: ndcg_per_feed(a, y, off, n) for name, a in forward.items()}
    all_ids = np.arange(len(n))

    def choose(mask):
        return max(forward_per, key=lambda a: forward_per[a][mask].mean())

    chosen = choose(early)
    forward["selected"] = forward[chosen]
    oof["selected"] = oof["historical"].copy()
    fold_modes = []
    for _, ids in folds:
        held = np.isin(all_ids, ids)
        name = choose(early & ~held)
        fold_modes.append(name)
        oof["selected"][held[g]] = oof[name][held[g]]

    metrics, comparisons = {}, {}
    for stage, arms, masks in (
        ("forward", forward, {"clean_early": early, "late": waves["late"]}),
        ("oof", oof, {"all": np.ones_like(early)}),
    ):
        scores = {k: ndcg_per_feed(v, y, off, n) for k, v in arms.items()}
        metrics[stage] = {
            k: official_report(lab, v, meta, g, masks)[0] for k, v in arms.items()
        }
        comparisons[stage] = {
            f"{left}_vs_{right}": {
                w: blend.pair(scores[left][m], scores[right][m], u[m], f[m])
                for w, m in masks.items()
            }
            for left, right in (
                ("ft", "source"),
                ("ft", "historical"),
                ("increment", "historical"),
                ("selected", "historical"),
            )
        }
    np.testing.assert_allclose(
        [metrics["oof"]["historical"]["all"], metrics["forward"]["historical"]["late"]],
        [0.396448, 0.397448],
        atol=0.000001,
        rtol=0,
    )
    report = {
        "weight": WEIGHT,
        "source_sha256": full_report["protocol"]["model_sha256"],
        "historical_sha256": {
            s: blend.sha256(ARCHIVE / f"historical-{s}.npy")
            for s in ("oof", "temporal", "test")
        },
        "selection": {"forward": chosen, "leave_fold_out": fold_modes},
        "official": metrics,
        "pairs": comparisons,
        "submission": None,
    }
    if chosen != "historical":
        test_arms = combine(
            ARCHIVE / "historical-test.npy",
            np.load(folder / "parent-test.npy"),
            np.load(folder / "test.npy"),
            nt,
        )
        report["submission"] = blend.serialize_submission(
            folder / "submission-historical-ft.parquet",
            test_arms[chosen],
            tk,
            blend.TEMPLATE,
        )
    json_out(folder / "historical-transfer.json", report)
    json_out(Path(__file__).with_name(f"{tag}-historical-transfer.json"), report)
    print(tag, chosen, metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("uniform", "student"))
    main(parser.parse_args().model)
