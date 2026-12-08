"""Transfer two earlier graph rankers and isolate the effect of their validation adaptation."""
import json
from hashlib import file_digest
from types import SimpleNamespace

import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed

from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import zscore
from ..fdx_pilot import blend, verify

OUT = HOST / "dec05_archived_adapters"
BASE = HOST / "dec05_gradient/e125"
MODELS = (("graph192-601", 512), ("student512-1621", 64))
WEIGHTS = (0., .05, .125, .25, .375, .5)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def matched(keys, path, column):
    table = pl.read_parquet(path, columns=[*validation.KEYS, column])
    if len(table) != len(keys):
        raise ValueError(f"Different number of keys for {path}")
    scores = keys.join(table, on=validation.KEYS, how="left", validate="1:1", maintain_order="left")[column]
    if scores.null_count() or not scores.is_finite().all():
        raise ValueError(f"Missing or non-finite score in {path}")
    return scores.to_numpy()


def predictions(stage, files):
    split = "test" if stage == "test" else "val"
    table, off, n, group = layout(split)
    fid = table["feed_id"].to_numpy()
    item = np.load(blend.FLAT / split / "cand_item_id.npy")
    keys = pl.DataFrame({"feed_id": fid[group], "item_id": item})
    wave = table["timestamp"].to_numpy() > validation.FIT_END if stage == "temporal" else np.ones(len(n), bool)
    stage_keys = keys.filter(wave[group])
    scores = {"raw": [], "adapted": []}
    for model, step in MODELS:
        parent = C / model
        folds = parent / f"folds-{step}-expanded"
        temporal = parent / f"finetune-{step}-expanded"
        source = parent / f"mean-{step}-{split}.parquet"
        raw = matched(keys, source, "score")
        proof = json.loads((folds / "submission-adapted.json").read_text())
        expected = {"oof": proof["matching_oof"], "test": proof["score_sha"],
                    "temporal": json.loads((temporal / "validation.json").read_text())["held_sha"]}
        path = {"oof": folds / "oof.parquet", "test": folds / "submission-adapted.parquet",
                "temporal": temporal / "held.parquet"}[stage]
        if digest(path) != expected[stage] or proof["variant"] != "adapted":
            raise ValueError(f"Archived fold predictions changed for {model}")
        files[f"{model}-{stage}"] = {"raw": str(source), "adapted": str(path), "sha256": expected[stage]}
        scores["raw"].append(zscore(raw, n)[wave[group]])
        scores["adapted"].append(zscore(matched(stage_keys, path, "score" if stage == "test" else "adapted"), n[wave]))
    anchor = zscore(np.load(BASE / f"historical-{stage}.npy"), n)[wave[group]]
    return (anchor, {k: np.mean(v, axis=0) for k, v in scores.items()}, wave, table, keys, off, n, group)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    files = {}
    anchor, variants, held, table, keys, off, n, group = predictions("temporal", files)
    users, f, t = (table[c].to_numpy() for c in ("user_id", "feed_id", "timestamp"))
    test_users = layout("test")[0]["user_id"].to_numpy()
    banned = np.union1d(users[(t > validation.TUNE_END) & (users > 0)], test_users[test_users > 0])
    early = (t > validation.FIT_END) & (t <= validation.TUNE_END) & ~np.isin(users, banned)
    late = t > validation.TUNE_END
    valid = verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT),
                                    table, group, keys.to_numpy())
    labels = valid["target"].to_numpy()
    scorer, signature = validation.organizer_scorer(C / "baseline.zip")
    def per(v, mask):
        sizes = n[mask]
        return ndcg_per_feed(v, labels[mask[group]], sizes.cumsum() - sizes, sizes)
    er = early[group][held[group]]
    grid = {arm: {w: float(per(((1-w)*anchor + w*v)[er], early).mean()) for w in WEIGHTS}
            for arm, v in variants.items()}
    weights = {k: max(g, key=g.get) for k, g in grid.items()}
    choice = max(weights, key=lambda k: grid[k][weights[k]])
    result = {"early_feeds": int(early.sum()), "selection": choice, "weights": weights, "early": grid,
              "organizer": signature, "metrics": {}, "files": files}
    (OUT / "early-selection.json").write_text(json.dumps(result, indent=2) + "\n")
    for stage, mask in (("temporal", late), ("oof", np.ones(len(t), bool))):
        if stage == "oof":
            anchor, variants, held, *_ = predictions(stage, files)
        rows = mask[group][held[group]]
        before = per(anchor[rows], mask)
        stats = {"baseline": float(before.mean())}
        paired = {}
        for arm, v in variants.items():
            w = weights[arm]
            scores = (1-w)*anchor + w*v
            values = per(scores[rows], mask)
            panel = valid.select("feed_id", "target").filter(mask[group]).with_columns(pl.Series("score", scores[rows]))
            actual = float(scorer(panel)["ndcg"])
            np.testing.assert_allclose(actual, values.mean(), atol=1e-10, rtol=0)
            stats[arm] = {"ndcg": actual, "vs_anchor": blend.pair(values, before, users[mask], f[mask])}
            paired[arm] = values
            if arm == choice:
                # The temporal archive supplied only the two held waves.
                base = np.load(BASE / f"historical-{stage}.npy").copy()
                base[held[group]] = scores
                np.save(OUT / f"{stage}.npy", base)
        stats["adapted_vs_raw"] = blend.pair(paired["adapted"], paired["raw"], users[mask], f[mask])
        result["metrics"][stage] = stats
    anchor, variants, _, _, test_keys, *_ = predictions("test", files)
    w = weights[choice]
    scores = (1-w)*anchor + w*variants[choice]
    np.save(OUT / "test.npy", scores)
    result["submission"] = blend.serialize_submission(OUT / "submission.parquet", scores, test_keys.to_numpy(), blend.TEMPLATE)
    (OUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(choice, weights, result["metrics"], flush=True)


if __name__ == "__main__":
    main()
