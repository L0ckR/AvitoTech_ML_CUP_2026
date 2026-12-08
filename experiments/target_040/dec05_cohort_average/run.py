"""Compare parameter and score averages of identically initialized FDX models."""
import json

import numpy as np
import torch
from avito_ranker.data.loader import load_split
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.training.predict import predict

from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_native.train import CAP, HISTORY, MAX_FEEDS
from ..dec05_history_choice.evaluate import HOST, RICH, run
from ..fdx_pilot.train import write_array

OUT = HOST / "dec05_cohort_average"


def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True, parents=True)
    # Both five-epoch SWAs use the same seed, initialization, feature schema and optimizer.
    left, right = (RICH / name for name in ("exam-adapted", "exam-uniform"))
    states = [torch.load(folder / "swa.pt", map_location="cpu", weights_only=True) for folder in (left, right)]
    if states[0]["config"] != states[1]["config"]:
        raise ValueError("Incompatible FDX models")
    receipts = [json.loads((folder / "source.json").read_text()) for folder in (left, right)]
    assert receipts[0]["source_seed"] == receipts[1]["source_seed"]
    cfg = RankerConfig.from_dict(states[0]["config"])
    bare = InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    model = Ranker(cfg)
    averaged = {}
    for k, a in states[0]["model"].items():
        b = states[1]["model"][k]
        if a.is_floating_point():
            averaged[k] = torch.lerp(a, b, 0.5)
        else:
            if not torch.equal(a, b):
                raise ValueError(f"Different non-floating buffer {k}")
            averaged[k] = a
    model.load_state_dict(averaged)
    for split in ("val", "test"):
        data = load_split(split, bare, "cpu", HISTORY)
        attach(split, data, bare)
        if data.view != cfg.view:
            raise ValueError("Input schema changed")
        for name, score in (("parameter", predict(model, data, max_candidates=CAP, max_feeds=MAX_FEEDS)),
                            ("logits", .5 * (np.load(left / f"swa-{split}.npy") + np.load(right / f"swa-{split}.npy")))):
            if score.dtype != np.float32 or not np.isfinite(score).all():
                raise ValueError(f"Invalid {split} scores")
            write_array(OUT / f"{name}-{split}.npy", score)
        print(split, data.n_candidates, flush=True)
        del data
    run("cohort_average")


if __name__ == "__main__":
    main()
