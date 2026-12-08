"""Use the same bounded student to measure sensitivity to stale co-visit and event counts."""
import json

import numpy as np
import torch
from avito_ranker.data.loader import load_split
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.training.predict import predict

from ..dec04_bounded_features.covis_inputs import NAMES, PREFIX, attach
from ..dec04_native.train import CAP, HISTORY, MAX_FEEDS
from ..dec04_readout.ridge import digest, score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import NATIVE, RICH
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array

SOURCE = NATIVE / "distilled/average-early"
OUT = NATIVE.parent / "dec05_student_views"
ANCHOR = NATIVE.parent / "dec05_pair_pool/trajectory-equal"
VIEWS = {"full": (), "without_covis": (0, 1, 2), "without_counts": (3, 4, 5, 6, 7),
         "context_only": tuple(range(8))}


def main():
    torch.set_num_threads(3)
    if json.loads((SOURCE/"selection.json").read_text())["selected"] != "1+2":
        raise ValueError("Unexpected student checkpoint")
    val, g, labels, test, keys, masks, early = split_data()
    sizes, test_sizes = val["M"].to_numpy(), test["M"].to_numpy()
    y = labels["target"].to_numpy()
    users, feeds = val["user_id"].to_numpy(), val["feed_id"].to_numpy()
    config = RankerConfig.from_dict(torch.load(RICH/"exam-adapted/source.pt", map_location="cpu", weights_only=True)["config"])
    bare = InputView(tuple(c for c in config.view.columns if c.file.startswith("ctx_")))
    model = Ranker(config).eval()
    model.load_state_dict(torch.load(SOURCE/"selected.pt", map_location="cpu", weights_only=True))
    OUT.mkdir(exist_ok=True, parents=True)

    def dataset(split):
        data = attach(split, load_split(split, bare, "cpu", HISTORY), bare)
        if data.view != config.view or tuple(c.file for c in data.view.columns[-8:]) != tuple(PREFIX+s for s in NAMES):
            raise ValueError("Counter inputs do not match the student checkpoint")
        return data

    def run(data, raw, tag, ids=None):
        data.inputs.extra = raw.clone()
        if VIEWS[tag]:
            data.inputs.extra[:, list(VIEWS[tag])] = 0
        return predict(model, data, ids, max_candidates=CAP, max_feeds=MAX_FEEDS)

    data = dataset("val")
    raw = data.inputs.extra
    early_rows = early[g]
    sizes_early = sizes[early]
    raw_parent = np.load(SOURCE/"early-val.npy")
    parent = zscore(raw_parent, sizes)[early_rows]
    curve = {}
    for tag in VIEWS:
        p = run(data, raw, tag, np.flatnonzero(early))[early_rows]
        if tag == "full":
            # Batch shapes differ slightly when predicting a subset. Use the actual
            # stored parent for the baseline to match the subsequent full-val recipe.
            if np.mean(np.abs(raw_parent[early_rows]-p)) > .03:
                raise ValueError("The intact student did not reproduce its earlier export")
            mixed = parent
        else:
            mixed = .5*(zscore(p, sizes_early) + parent)
        curve[tag] = float(score(sizes_early, y[early_rows], mixed).mean())
    selected = max(curve, key=curve.get)
    result = {"student_sha256":digest(SOURCE/"selected.pt"), "early": curve, "selection":selected,
              "feeds_for_selection":int(early.sum()), "masked_columns":VIEWS,
              "within_student_weight":0.5, "within_ensemble_weight":0.125}
    print("Selected view", selected, curve, flush=True)
    # Measure an explicit fixed negative-control intervention even if full wins.
    for split in ("val", "test"):
        if split == "test":
            del data, raw
            data = dataset("test")
            raw = data.inputs.extra
        n = sizes if split=="val" else test_sizes
        original = zscore(np.load(SOURCE/f"early-{split}.npy"), n)
        tag = "context_only" if selected=="full" else selected
        altered = zscore(run(data, raw, tag), n)
        if not np.isfinite(altered).all():
            raise ValueError("Invalid masked-view scores")
        ensemble = original if selected=="full" else .5*(original+altered)
        write_array(OUT/f"selected-{split}.npy", ensemble)
        for mode in (("oof","temporal") if split=="val" else ("test",)):
            base = zscore(np.load(ANCHOR/f"{mode}.npy"),n)
            combined = .875*base + .125*zscore(ensemble,n)
            if mode=="test":
                result["submission"] = blend.serialize_submission(OUT/"submission.parquet", combined, keys, blend.TEMPLATE)
                continue
            m = masks["all" if mode=="oof" else "late"]
            values = {"parent":original, "intervention":altered, "selected":ensemble,
                      "anchor":base, "combined":combined}
            per = {k:score(n,y,v)[m] for k,v in values.items()}
            stats = {}
            for name,v in values.items():
                official, signature = scores.official_report(labels,v,val,g,{"held":m})
                np.testing.assert_allclose(official["held"],per[name].mean(),rtol=0,atol=2e-10)
                stats[name] = official["held"]
            for left,right in (("selected","parent"),("combined","anchor")):
                stats[f"{left}_minus_{right}"] = blend.pair(per[left],per[right],users[m],feeds[m])
            result[mode] = stats
            result["organizer"] = signature
            print(mode, stats, flush=True)
    (OUT/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__=="__main__":
    main()
