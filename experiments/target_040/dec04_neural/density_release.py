"""Verify the equally budgeted E125 arms and issue the checkpoint selected on the early wave."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed

from .. import validation
from ..dec04_ensemble.mixer import C, layout
from ..fdx_pilot import blend, verify
from .density import HOST


def main():
    directory = HOST / "dec04_neural/e125-density"
    receipt = json.loads((directory / "result.json").read_text())
    paths = {name: directory / name for name in receipt["arms"]}
    paths["initial"] = directory.parent / "e125-checkpoints"

    meta, offsets, sizes, group = layout("val")
    feeds = meta["feed_id"].to_numpy()
    users = meta["user_id"].to_numpy()
    ids = np.load(blend.FLAT / "val/cand_item_id.npy")
    keys = np.column_stack((feeds[group], ids))
    params = SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT)
    labels = verify.validation_frame(params, meta, group, keys)
    target = labels["target"].to_numpy()
    masks = blend.wave_masks(meta)
    scorer, signature = validation.organizer_scorer(C / "baseline.zip")
    official, per_feed = {}, {}
    for name, folder in paths.items():
        scores = np.load(folder / "source-val.npy")
        per_feed[name] = ndcg_per_feed(scores, target, offsets, sizes)
        frame = labels.with_columns(pl.Series("score", scores))
        official[name] = {}
        for wave in ("all", "early", "late"):
            mask = masks[wave]
            value = scorer(frame.filter(mask[group]))["ndcg"]
            np.testing.assert_allclose(value, per_feed[name][mask].mean(), rtol=0, atol=1e-10)
            official[name][wave] = float(value)
    pairs = {}
    for left, right in (("uniform", "initial"), ("density", "uniform"), ("density", "initial"),
                        ("density-covis", "density"), ("density-covis", "initial")):
        pairs[f"{left}_minus_{right}"] = {
            wave: blend.pair(per_feed[left][masks[wave]], per_feed[right][masks[wave]],
                             users[masks[wave]], feeds[masks[wave]]) for wave in ("all", "late")
        }
    selected = max(official, key=lambda a: official[a]["early"])
    meta_test, _, _, group_test = layout("test")
    keys_test = np.column_stack((meta_test["feed_id"].to_numpy()[group_test],
                                 np.load(blend.FLAT / "test/cand_item_id.npy")))
    test = np.load(paths[selected] / "source-test.npy")
    assert test.shape == (len(keys_test),) and np.isfinite(test).all()
    file = blend.serialize_submission(directory / "submission-e125-density-selected.parquet",
                                      test, keys_test, blend.TEMPLATE)
    result = dict(organizer=signature, selected_on_early_including_initial=selected,
                  metrics=official, comparisons=pairs, subset_sha256=receipt["subset_sha256"],
                  val_feeds={wave: int(mask.sum()) for wave, mask in masks.items() if wave in ("all", "early", "late")},
                  source_union_feeds=receipt["union_feeds"], updates_each=receipt["steps"], file=file)
    (directory / "official.json").write_text(json.dumps(result, indent=2) + "\n")
    Path(__file__).with_name("density-results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
