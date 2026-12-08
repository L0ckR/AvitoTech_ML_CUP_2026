"""Transfer within-category and between-category changes of the same fine-tuned student."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.finetune import user_folds

from ..dec04_ensemble.mixer import layout
from ..dec04_stack.scores import official_report
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import digest, json_out
from ..fdx_pilot import blend, verify
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import write_array
from .archived_transfer import ARCHIVE
from .finish import ANCHOR, PREFIX
from .run import ROOT

OUT = ROOT / "category-delta"
SOURCE = ROOT / "student"
WEIGHTS = {"strict": 0.125, "student": 0.75, "historical": 0.125}
MODES = ("none", "within", "between", "both")


def split_keys(split, table, row_feed):
    keys = np.column_stack(
        [
            table["feed_id"].to_numpy()[row_feed],
            np.load(blend.FLAT / split / "cand_item_id.npy"),
        ]
    ).astype("i4")
    frame = pl.DataFrame(keys, schema=["feed_id", "item_id"], orient="row")
    assert frame.unique().height == len(keys)
    path = OUT / f"{split}-keys.parquet"
    frame.write_parquet(path)
    assert pl.read_parquet(path).equals(frame)
    return (
        keys,
        frame,
        {
            "rows": len(keys),
            "array_sha256": digest(keys),
            "parquet_sha256": blend.sha256(path),
        },
    )


def verify_inputs(keyframe):
    records = {}
    source_order = keyframe.with_row_index("flat_index")
    template = pl.read_parquet(blend.TEMPLATE, columns=["feed_id", "item_id"])
    order = template.join(
        source_order,
        on=["feed_id", "item_id"],
        how="left",
        validate="1:1",
        maintain_order="left",
    )["flat_index"]
    assert order.null_count() == 0
    expected_order = order.to_numpy()
    _, _, test_sizes, _ = layout("test")
    for model in ("uniform", "student"):
        folder = ROOT / model
        meta = json.loads((folder / "results.json").read_text())
        raw = np.load(folder / "test.npy")
        prev = normalize(np.load(folder / "parent-test.npy"), test_sizes)
        fitted = normalize(raw, test_sizes)
        parent_weight = meta["selection"]["parent_mix"]["forward"]
        expected = {
            "ft": raw,
            "half_parent": 0.5 * (prev + fitted),
            "parent_ft": (1 - parent_weight) * prev + parent_weight * fitted,
        }
        if "strict" in meta["files"]:
            mode, w = meta["selection"]["transfer_global"]
            original = normalize(np.load(ANCHOR / f"{PREFIX}-test.npy"), test_sizes)
            expected["strict"] = (
                (1 - w) * original + w * fitted
                if mode == "direct"
                else original + w * (fitted - prev)
            )
        for rec in meta["oof_folds"]:
            receipt = folder / f"fold{rec['fold']}/complete.json"
            fold = json.loads(receipt.read_text())
            for name, sha in fold["files"].items():
                assert blend.sha256(receipt.parent / fold["device"] / name) == sha
        records[model] = {}
        for label, item in meta["files"].items():
            path = Path(item["file"])
            actual = pl.read_parquet(path)
            assert actual.schema == {
                "feed_id": pl.Int32,
                "item_id": pl.Int32,
                "score": pl.Float32,
            }
            assert actual.select("feed_id", "item_id").equals(template)
            np.testing.assert_array_equal(
                actual["score"].to_numpy(), expected[label][expected_order]
            )
            assert len(actual) == item["rows"] == len(expected_order)
            assert blend.sha256(path) == item["sha256"]
            records[model][label] = item["sha256"]
    return records


def groups_for(split, row_feed):
    category = np.load(blend.FLAT / split / "cand_category_id.npy")
    assert category.shape == row_feed.shape
    order = np.lexsort((category, row_feed))
    changed = (np.diff(category[order]) != 0) | (np.diff(row_feed[order]) != 0)
    starts = np.r_[0, np.flatnonzero(changed) + 1]
    sizes = np.diff(np.r_[starts, len(category)])
    inverse = np.empty(len(category), "i4")
    inverse[order] = np.repeat(np.arange(len(sizes), dtype="i4"), sizes)
    return inverse, sizes


def components(fitted, parent, group, counts):
    raw = fitted.astype("f8") - parent
    mean = np.bincount(group, weights=raw) / counts
    between = mean[group]
    within = raw - between
    err = np.abs(np.bincount(group, weights=within) / counts).max()
    assert err < 1e-10
    np.testing.assert_allclose(within + between, raw, atol=1e-13, rtol=0)
    return {
        "none": np.zeros_like(parent),
        "within": within.astype("f4"),
        "between": between.astype("f4"),
        "both": (fitted - parent),
    }


def baselines(stage, sizes, parent):
    return {
        "strict": normalize(np.load(ANCHOR / f"{PREFIX}-{stage}.npy"), sizes),
        "student": parent,
        "historical": normalize(np.load(ARCHIVE / f"historical-{stage}.npy"), sizes),
    }


def component_energy(delta):
    a, b = delta["within"].astype("f8"), delta["between"].astype("f8")
    wa, wb = np.dot(a, a), np.dot(b, b)
    remainder = np.abs(a + b - delta["both"]).max()
    cross = float(np.dot(a, b) / max(np.sqrt(wa * wb), 1e-12))
    assert remainder < 2e-6 and abs(cross) < 1e-6
    return {
        "within_share_squared_change": float(wa / (wa + wb)),
        "between_share_squared_change": float(wb / (wa + wb)),
        "inner_product_normalized": cross,
        "max_reconstruction_error": float(remainder),
    }


def main():
    OUT.mkdir(exist_ok=True)
    vm, off, n, g = layout("val")
    tm, _, nt, gt = layout("test")
    tk, tkframe, tkcheck = split_keys("test", tm, gt)
    verified = verify_inputs(tkframe)
    vk, _, vkcheck = split_keys("val", vm, g)
    lab = verify.validation_frame(
        SimpleNamespace(flat=blend.FLAT, raw=blend.TEMPLATE.parent), vm, g, vk
    )
    y = lab["target"].to_numpy()
    uid, fid = vm["user_id"].to_numpy(), vm["feed_id"].to_numpy()
    tu = tm["user_id"].to_numpy()
    _, _, waves = temporal_split()
    early, late = waves["early"], waves["late"]
    clean = early & ~np.isin(uid, tu[tu > 0]) & ~np.isin(uid, uid[late & (uid > 0)])
    assert clean.sum() == 2052 and late.sum() == 4811
    folds = user_folds(uid, 5)
    feeds = np.arange(len(n))
    conf = json.loads((SOURCE / "selection.json").read_text())
    group, counts = groups_for("val", g)
    fwd_parent = normalize(np.load(SOURCE / "forward/parent-val.npy"), n)
    # Published temporal scores carry the selected source's own logits on the fitting period.
    source_val = normalize(np.load(SOURCE / "temporal-val.npy"), n)
    fwd_parent[~(early | late)[g]] = source_val[~(early | late)[g]]
    fwd_base = baselines("temporal", n, fwd_parent)
    forward_arms = {}
    for arm in {conf["global_ft_arm"], *conf["per_fold_ft_arm"]}:
        trained = normalize(np.load(SOURCE / f"forward/{arm}-val.npy"), n)
        trained[~(early | late)[g]] = fwd_parent[~(early | late)[g]]
        forward_arms[arm] = components(trained, fwd_parent, group, counts)

    parent = np.full(len(g), np.nan, "f4")
    for j, (_, held) in enumerate(folds):
        fr = SOURCE / f"fold{j}"
        rec = json.loads((fr / "complete.json").read_text())
        parent[np.isin(feeds, held)[g]] = np.load(fr / rec["device"] / "oof-parent.npy")
    assert np.isfinite(parent).all()
    parent = normalize(parent, n)
    oof = components(
        normalize(np.load(SOURCE / "oof-val.npy"), n), parent, group, counts
    )
    oof_base = baselines("oof", n, parent)
    test_parent = normalize(np.load(SOURCE / "parent-test.npy"), nt)
    test_group, test_counts = groups_for("test", gt)
    test = components(
        normalize(np.load(SOURCE / "test.npy"), nt),
        test_parent,
        test_group,
        test_counts,
    )
    test_base = baselines("test", nt, test_parent)
    events = {}
    for target, weight in WEIGHTS.items():
        eg, ey = clean[g], y[clean[g]]
        en = n[clean]
        eo = en.cumsum() - en
        grids = {
            arm: np.stack(
                [
                    ndcg_per_feed(
                        fwd_base[target][eg] + weight * delta[mode][eg], ey, eo, en
                    )
                    for mode in MODES
                ]
            )
            for arm, delta in forward_arms.items()
        }
        full_arm = conf["global_ft_arm"]
        fwd = MODES[int(grids[full_arm].mean(axis=1).argmax())]
        per_fold = []
        fold_oof = oof_base[target].copy()
        for j, (_, held) in enumerate(folds):
            eligible = ~np.isin(feeds[clean], held)
            name = MODES[
                int(
                    grids[conf["per_fold_ft_arm"][j]][:, eligible].mean(axis=1).argmax()
                )
            ]
            per_fold.append(name)
            rows = np.isin(feeds, held)[g]
            fold_oof[rows] += weight * oof[name][rows]
        selected = {
            "oof": fold_oof,
            "forward": fwd_base[target] + weight * forward_arms[full_arm][fwd],
            "test": test_base[target] + weight * test[fwd],
        }
        result = {
            "weight": weight,
            "forward_mode": fwd,
            "fold_modes": per_fold,
            "metrics": {},
            "paired": {},
            "arrays": {},
        }
        for stage, base, residual, masks in (
            ("oof", oof_base[target], oof, {"all": np.ones_like(clean)}),
            (
                "forward",
                fwd_base[target],
                forward_arms[full_arm],
                {"clean_early": clean, "late": late},
            ),
        ):
            aligned = {m: base + weight * residual[m] for m in MODES}
            aligned["selected"] = selected[stage]
            per = {m: ndcg_per_feed(v, y, off, n) for m, v in aligned.items()}
            result["metrics"][stage] = {
                m: official_report(lab, v, vm, g, masks)[0] for m, v in aligned.items()
            }
            result["paired"][stage] = {
                f"{a}_vs_{b}": {
                    wave: blend.pair(per[a][ids], per[b][ids], uid[ids], fid[ids])
                    for wave, ids in masks.items()
                }
                for a, b in (
                    ("selected", "none"),
                    ("selected", "both"),
                    ("within", "between"),
                )
            }
        for stage, values in selected.items():
            path = OUT / f"{target}-{stage}.npy"
            write_array(path, values)
            result["arrays"][stage] = blend.sha256(path)
        if fwd != "none":
            result["submission"] = blend.serialize_submission(
                OUT / f"submission-{target}.parquet",
                selected["test"],
                tk,
                blend.TEMPLATE,
            )
        events[target] = result
    report = {
        "key_files": {"val": vkcheck, "test": tkcheck},
        "input_submissions_independently_verified": verified,
        "clean_early_feeds": int(clean.sum()),
        "late_feeds": int(late.sum()),
        "modes": MODES,
        "feed_category_groups": {
            "val": len(counts),
            "test": len(test_counts),
            "singletons_val": int((counts == 1).sum()),
            "singletons_test": int((test_counts == 1).sum()),
        },
        "change_energy": {"oof": component_energy(oof), "test": component_energy(test)},
        "selection_sources": {
            "forward": conf["global_ft_arm"],
            "oof": conf["per_fold_ft_arm"],
        },
        "results": events,
    }
    json_out(OUT / "results.json", report)
    json_out(Path(__file__).with_name("student-category-delta.json"), report)
    print(
        {
            k: (
                v["forward_mode"],
                v["metrics"]["oof"]["selected"],
                v["metrics"]["forward"]["selected"],
            )
            for k, v in events.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    main()
