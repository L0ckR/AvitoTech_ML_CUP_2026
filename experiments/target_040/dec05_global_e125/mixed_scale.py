"""Use the measured global LambdaMART/E125 ensemble again after replacing only its E125 models."""

import json
from pathlib import Path

import numpy as np

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .train import ARMS, NATIVE, ROOT

SCALED = ROOT / "scaled-65536-e4"
OUT = SCALED / "with-global-trees"
TREES = NATIVE.parent / "dec05_global_panel"
PAIR = NATIVE.parent / "dec05_global_pair"
HISTORY = NATIVE.parent / "dec05_global_history_tree"


def source_budget(*, history=False, size=65536, history_dir=HISTORY):
    tree_meta = json.loads((TREES / "panel.json").read_text())
    network_meta = json.loads((ROOT / f"scaled-{size}-e4/protocol.json").read_text())
    pair_meta = json.loads((PAIR / "protocol.json").read_text())
    with np.load(NATIVE / "global-panel.npz") as g:
        roster = g["roster"]
        pilot = roster[g["pilot"]]
    scoped = []
    components = {}
    for arm in ARMS:
        big = np.load(ROOT / f"scaling/{arm}-{size}-fidx.npy")
        prev = np.load(TREES / f"{arm}-fidx.npy")
        if (
            digest(big) != network_meta["source_fidx_sha256"][arm]
            or digest(prev) != tree_meta["arms"][arm]["fidx_sha256"]
            or not np.isin(prev, big).all()
        ):
            raise ValueError(f"{arm} source nesting failed")
        if arm == "adapted" and digest(prev) != pair_meta["source_sha256"]:
            raise ValueError("Different PairRanker donors")
        scoped.extend((big, prev))
        components[f"e125_{arm}"] = digest(big)
        components[f"tree_{arm}"] = digest(prev)
    offsets = np.load(TREES / "offset-calibration-fidx.npy")
    if (
        digest(offsets) != tree_meta["offset_fidx_sha256"]
        or digest(pilot) != tree_meta["policy_fit_sha256"]
    ):
        raise ValueError("Calibration or policy fit changed")
    labeled = np.unique(np.concatenate([*scoped, offsets]))
    full = np.union1d(labeled, pilot)
    if history:
        donors = np.load(history_dir / "donors-fidx.npy")
        if (
            digest(donors)
            != json.loads((history_dir / "features.json").read_text())["donors_sha256"]
        ):
            raise ValueError("History donors differ")
        components["history_donors"] = digest(donors)
        full = np.union1d(full, donors)
    if not np.isin(full, roster).all() or len(full) * 5 >= network_meta["total_train"]:
        raise ValueError("Raw-scope budget")
    return {
        "source_fidx_sha256": components,
        "offset_sha256": digest(offsets),
        "pair_uses": "exact adapted tree rows",
        "unique_supervised": len(labeled),
        "offset_calibration_rows": len(offsets),
        "history_donors": len(donors) if history else 0,
        "history_donor_overlap_with_labeled": len(np.intersect1d(donors, labeled))
        if history
        else 0,
        "policy_fit_rows": len(pilot),
        "union_with_policy_fit": len(full),
        "union_with_policy_sha256": digest(full),
        "labeled_sha256": digest(labeled),
        "global_roster_sha256": digest(roster),
        "source_metadata_screened": network_meta["total_train"],
    }


def main():
    OUT.mkdir(exist_ok=True)
    val, g, labels, test, keys, masks, clean = split_data()
    sizes = val["M"].to_numpy()
    ts = test["M"].to_numpy()
    y = labels["target"].to_numpy()
    u = val["user_id"].to_numpy()
    f = val["feed_id"].to_numpy()
    masks = {**masks, "early_disjoint": clean}
    sources = {}
    pred = {}
    for split, n in (("val", sizes), ("test", ts)):
        files = {
            "uniform_tree": TREES / f"uniform-{split}.npy",
            "adapted_tree": TREES / f"adapted-{split}.npy",
            "small_quarter": TREES / f"global-four-quarter-{split}.npy",
            "networks": SCALED / f"equal-{split}.npy",
            "pair": PAIR / f"{split}.npy",
        }
        inp = {k: np.load(v) for k, v in files.items()}
        sources[split] = {name: ridge.digest(path) for name, path in files.items()}
        tree = 0.5 * (
            normalize(inp["uniform_tree"], n) + normalize(inp["adapted_tree"], n)
        )
        quarter = 0.5 * (tree + inp["networks"])
        pred[split] = {
            "small_quarter": inp["small_quarter"],
            "tree": tree,
            "networks": inp["networks"],
            "pair": inp["pair"],
            "quarter": quarter,
            "quarter_plus_pair": 0.75 * ridge.zscore(quarter, n)
            + 0.25 * ridge.zscore(inp["pair"], n),
        }
    rep = {
        "source": source_budget(),
        "input_file_sha256": sources,
        "metrics": {},
        "paired": {},
        "protocol": "Equal quarter of per-feed standardized predictions from two source-only 16k LightGBM LambdaMART models and two source-only 64k E125 models; alternate = .75 * z(quarter) + .25 * z(raw 16k PairRanker). All weights fixed before 64k full validation. No target fitting.",
        "next_scale_test": "64k quarter vs 16k quarter: all and late each improve by at least .002 and the all-feed paired 95% lower limit is positive. Inform GPU coordinator; need an available 2.25 GiB allocation, with at least 5 GiB physical VRAM free before initial admission.",
    }
    per = {}
    for name, p in pred["val"].items():
        rep["metrics"][name], rep["organizer"] = scores.official_report(
            labels, p, val, g, masks
        )
        per[name] = ridge.score(sizes, y, p)
        for k, m in masks.items():
            np.testing.assert_allclose(
                per[name][m].mean(), rep["metrics"][name][k], atol=2e-10, rtol=0
            )
    for a, b in (
        ("quarter", "small_quarter"),
        ("quarter", "networks"),
        ("quarter", "tree"),
        ("quarter_plus_pair", "quarter"),
        ("quarter_plus_pair", "networks"),
        ("quarter_plus_pair", "small_quarter"),
    ):
        rep["paired"][f"{a}_minus_{b}"] = {
            k: blend.pair(per[a][m], per[b][m], u[m], f[m]) for k, m in masks.items()
        }
    for a, folder, stem in (
        ("tree", TREES / "quarter.json", "tree_equal"),
        ("small_quarter", TREES / "quarter.json", "quarter"),
        ("networks", SCALED / "results.json", "equal"),
    ):
        old = json.loads(folder.read_text())["metrics"][stem]
        for k, v in old.items():
            np.testing.assert_allclose(rep["metrics"][a][k], v, atol=2e-10, rtol=0)
    gain = rep["paired"]["quarter_minus_small_quarter"]
    rep["next_scale_met"] = bool(
        gain["all"]["delta_ndcg"] >= 0.002
        and gain["late"]["delta_ndcg"] >= 0.002
        and gain["all"]["cluster_bootstrap_ci95"][0] > 0
    )
    rep["selected_on_clean_early"] = max(
        ("quarter", "quarter_plus_pair"),
        key=lambda a: rep["metrics"][a]["early_disjoint"],
    )
    for a in ("quarter", "quarter_plus_pair"):
        for split in ("val", "test"):
            write_array(OUT / f"{a}-{split}.npy", pred[split][a])
        rep.setdefault("submissions", {})[a] = blend.serialize_submission(
            OUT / f"{a}-submission.parquet", pred["test"][a], keys, blend.TEMPLATE
        )
    rep["modified_test_rankings"] = blend.test_changes(
        pred["test"]["quarter_plus_pair"],
        pred["test"]["quarter"],
        np.repeat(np.arange(len(ts)), ts),
        ts,
        keys[:, 1],
    )
    json_out(OUT / "results.json", rep)
    json_out(Path(__file__).with_name("scaled-65536-mixed.json"), rep)
    print(rep["metrics"], rep["submissions"], rep["next_scale_met"], flush=True)
    histout = SCALED / "with-history-trees"
    histout.mkdir(exist_ok=True)
    note = {
        "source": source_budget(history=True),
        "metrics": {},
        "paired": {},
        "input_file_sha256": {},
        "protocol": "Secondary fixed replacement of both LambdaMART inputs by the earlier global donor-history versions. Same weights and untouched 64k models as primary; no further weight selection.",
    }
    for split, n in (("val", sizes), ("test", ts)):
        paths = [HISTORY / a / f"true-{split}.npy" for a in ARMS]
        note["input_file_sha256"][split] = [ridge.digest(path) for path in paths]
        trees = 0.5 * sum(normalize(np.load(path), n) for path in paths)
        q = 0.5 * (trees + pred[split]["networks"])
        variants = {
            "quarter": q,
            "quarter_plus_pair": 0.75 * ridge.zscore(q, n)
            + 0.25 * ridge.zscore(pred[split]["pair"], n),
        }
        for arm, p in variants.items():
            write_array(histout / f"{arm}-{split}.npy", p)
            if split == "val":
                note["metrics"][arm], note["organizer"] = scores.official_report(
                    labels, p, val, g, masks
                )
                hp = ridge.score(n, y, p)
                for k, mask in masks.items():
                    np.testing.assert_allclose(
                        note["metrics"][arm][k], hp[mask].mean(), atol=2e-10, rtol=0
                    )
                note["paired"][arm + "_minus_plain"] = {
                    k: blend.pair(hp[m], per[arm][m], u[m], f[m])
                    for k, m in masks.items()
                }
                if arm == "quarter":
                    base_history = hp
                else:
                    note["paired"]["pair_component"] = {
                        k: blend.pair(hp[m], base_history[m], u[m], f[m])
                        for k, m in masks.items()
                    }
            else:
                note.setdefault("submissions", {})[arm] = blend.serialize_submission(
                    histout / f"{arm}-submission.parquet", p, keys, blend.TEMPLATE
                )
    note["selected_on_clean_early"] = max(
        note["metrics"], key=lambda a: note["metrics"][a]["early_disjoint"]
    )
    json_out(histout / "results.json", note)
    json_out(Path(__file__).with_name("scaled-65536-history-trees.json"), note)
    print("history trees", note["metrics"], note["submissions"], flush=True)


if __name__ == "__main__":
    main()
