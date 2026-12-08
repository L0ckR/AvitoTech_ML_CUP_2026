"""Read the actual input rosters of published and archived CatBoost results."""
import ast
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest
from evaluate import ranking_metrics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = Path("/tmp/avito-ml-cup-2026")
R02 = Path("/tmp/avito-fulltrain/results/train-r02")
H1 = Path("/tmp/avito-fulltrain/hypothesis-results/hypotheses-r02/h1")
TEACHER = CACHE / "scale-position-r01"
PREPARED = CACHE / "prep-r01-output/features"


def models():
    names = {
        "main-train-r01": ["baseline", "catboost", "catboost_val_priors"],
        "position-train-r01": ["catboost_position"],
        "scale-catboost-r01": ["catboost", "catboost_val_priors"],
        "scale-position-r01": ["catboost_position"],
        "scale-lgb-r01-output/run": ["catboost_val_priors", "lightgbm_debiased", "lightgbm_adapted"],
    }
    out = {}
    keys = ["feed_id", "item_id", "target", "tuning"]
    official_keys = pl.read_parquet(R02 / "ensemble-validation.parquet").select(keys).sort("feed_id", "item_id")
    for key, choose in names.items():
        folder = CACHE / key
        receipt = folder / "run.json"
        doc = json.loads(receipt.read_text())
        n = len(doc["train_files"])
        assert len(set(doc["train_files"])) == n
        out[key] = {
            "configured_train_shards": doc["config"]["train_shards"],
            "actual_prepared_production_shards": n,
            "run_sha256": digest(receipt),
            "models": {},
        }
        saved = pl.read_parquet(folder / "validation_predictions.parquet", columns=[*keys, *choose]).sort("feed_id", "item_id")
        assert saved.select(keys).cast(official_keys.schema).equals(official_keys)
        early = saved["tuning"].to_numpy()
        for tag in choose:
            m = doc["models"][tag]
            rows = m["train_rows"]
            source = ("randomized_early" if rows == 727761 else
                      "production_then_randomized_early" if m["init_from"] else "production")
            if tag == "lightgbm_adapted":
                assert m["init_from"] is not None and rows == 727761
                source = "production_then_randomized_early"
            file = folder / (tag + (".txt" if tag.startswith("lightgbm") else ".cbm"))
            assert file.exists()
            for name, mask in (("tuning", early), ("holdout", ~early)):
                val = saved.filter(mask)
                met = ranking_metrics(val["feed_id"], val["target"], val[tag])
                np.testing.assert_allclose(met["ndcg"], m[name]["ndcg"], atol=1e-12, rtol=0.)
            out[key]["models"][tag] = {
                "fit_rows": rows, "fit_source": source, "trees": m["trees"], "features": len(m["features"]),
                "early_ndcg": m["tuning"]["ndcg"], "late_ndcg": m["holdout"]["ndcg"],
                "model_sha256": digest(file), "both_ndcg_values_replayed_on_official_keys": True,
            }
    receipt = json.loads((ROOT / "solution/report.json").read_text())
    source = receipt["training"]["catboost_classifier"]
    release = ROOT / "solution/catboost.cbm"
    assert digest(release) == receipt["sha256"]["catboost.cbm"]
    seeds = {s: json.loads((R02 / f"seed-{s}/run.json").read_text()) for s in (666, 42, 2026)}
    main = seeds[666]
    cfg = main["model_params"]
    production = main["pretraining"]
    assert len(production["parts"]) == 512 and len(set(production["parts"])) == 512
    assert production["feeds"] == 3151208 and production["candidates"] == 246745836
    for run in seeds.values():
        assert all(run["pretraining"][k] == production[k] for k in ("parts", "feeds", "candidates"))
        assert run["config"]["loss"] == "listnet" and run["protocol"]["fit_feeds"] == 7543
    official_path = CACHE / "baseline/catboost_baseline.py"
    official = {}
    for a in ast.parse(official_path.read_text()).body:
        if isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name):
            key = a.targets[0].id
            if key in {"MODEL_PARAMS", "DATA_PARAMS", "FIT_PARAMS"}:
                official[key] = ast.literal_eval(a.value)
    assert official["DATA_PARAMS"] == {"train_feeds": 0, "val_feeds": 0}
    return {
        "official_default_recipe": {"data": official["DATA_PARAMS"], "model": official["MODEL_PARAMS"],
                                    "fit": official["FIT_PARAMS"], "candidate_features": 9,
                                    "source_sha256": digest(official_path)},
        "archives": out,
        "release_CatBoost": {"training_source": "randomized_early", "fit_feeds": source["protocol"]["fit_feeds"],
                              "prior_train_sources": len(source["prior_sources"]["sources"]),
                              "model_sha256": digest(release)},
        "r02": {"pretrain_rows_per_seed": production["candidates"], "pretrain_feeds_per_seed": production["feeds"],
                 "production_shards": len(production["parts"]), "architecture": cfg, "adaptation_loss": "listnet",
                 "adaptation_feeds_per_seed": 7543, "selected_adaptation_epoch": {
                     str(s): seed["selected_epoch"] for s, seed in seeds.items()}},
    }


if __name__ == "__main__":
    path = HERE / "inventory.json"
    path.write_text(json.dumps(models(), indent=2, allow_nan=False) + "\n")
    print(path, flush=True)
