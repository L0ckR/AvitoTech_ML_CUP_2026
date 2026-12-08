"""Compare the released density and uniform FDX blends on the same slates."""
import json

import numpy as np
from avito_ranker.metrics import ndcg_per_feed

from .. import validation
from ..dec04_ensemble.mixer import layout
from ..fdx_pilot import blend
from .panel import OUT


def main():
    root = OUT / "panel-density160/covis"
    previous, current = root / "first-comparison", root / "comparison"
    summary = json.loads((current / "results.json").read_text())
    incumbent = json.loads((previous / "results.json").read_text())
    cases = {
        "strict": (current, previous, "strict_gradient", "strict_gradient"),
        "swa_density_vs_uniform": (root / "exam-adapted", root / "exam-uniform", "swa", "swa"),
    }
    val, offsets, sizes, _ = layout("val")
    users, feeds = (val[k].to_numpy() for k in ("user_id", "feed_id"))
    late = val["timestamp"].to_numpy() > validation.TUNE_END
    labels = np.load(blend.FLAT / "val/cand_target.npy")
    result = {}
    for name, (new, old, new_prefix, old_prefix) in cases.items():
        result[name] = {}
        for stage, mask in (("oof", np.ones(len(val), bool)), ("temporal", late)):
            suffix = stage if name == "strict" else "val"
            arrays = [ndcg_per_feed(np.load(folder / f"{prefix}-{suffix}.npy"), labels, offsets, sizes)[mask]
                      for folder, prefix in ((new, new_prefix), (old, old_prefix))]
            if name == "strict":
                for values, report in zip(arrays, (summary, incumbent), strict=True):
                    section = report["blends"]["strict_gradient"]
                    np.testing.assert_allclose(values.mean(), section["arms"][section["selected"]][stage], atol=1e-10, rtol=0)
            result[name][stage] = blend.pair(*arrays, users[mask], feeds[mask])
    _, _, test_sizes, row_feed = layout("test")
    result["strict"]["test"] = blend.test_changes(
        np.load(current / "strict_gradient-test.npy"), np.load(previous / "strict_gradient-test.npy"),
        row_feed, test_sizes, np.load(blend.FLAT / "test/cand_item_id.npy"))
    (current / "paired-to-previous.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
