"""Evaluate the first two source snapshots while the GPU completes five epochs."""
import argparse
import json

import numpy as np
import torch
from avito_ranker.data.loader import load_split
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.training.predict import predict

from .. import validation
from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_ensemble.mixer import layout
from ..dec05_history_choice.evaluate import NATIVE, RICH, run
from ..fdx_pilot.train import write_array
from .train import CAP, HISTORY, MAX_FEEDS


def main(average=False):
    torch.set_num_threads(3)
    dest = NATIVE / ("distilled/average-early" if average else "distilled/two-epochs")
    dest.mkdir(exist_ok=True, parents=True)
    source = NATIVE / "distilled/exam-student"
    state = torch.load(RICH / "exam-adapted/source.pt", map_location="cpu", weights_only=True)
    cfg = RankerConfig.from_dict(state["config"])
    bare = InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    model = Ranker(cfg).eval()
    left = np.load(NATIVE/"distilled/source-fidx.npy")
    if len(left) > 630241 or len(left) != len(np.unique(left)):
        raise ValueError("Invalid training panel")
    val, _, n, rows = layout("val")
    t, u = (val[k].to_numpy() for k in ("timestamp", "user_id"))
    test_users = layout("test")[0]["user_id"].to_numpy()
    banned = np.union1d(test_users[test_users>0], u[(u>0)&(t>validation.TUNE_END)])
    early = (t>validation.FIT_END)&(t<=validation.TUNE_END)&~np.isin(u,banned)
    if early.sum() != 2052:
        raise ValueError("Different early evaluation roster")
    def dataset(split):
        data = load_split(split, bare, "cpu", HISTORY)
        attach(split, data, bare)
        if data.view != cfg.view:
            raise ValueError("Incorrect bounded student feature schema")
        return data
    data = dataset("val")
    scores = {}
    choices = {"1":(1,), "2":(2,)}
    if average:
        choices = {"1":(1,), "1+2":(1,2), "2+3":(2,3), "1+2+3":(1,2,3)}
    states = {e:torch.load(source / f"epoch-{e}.pt", map_location="cpu", weights_only=True)
              for e in sorted({e for es in choices.values() for e in es})}
    def apply(epochs):
        state = states[epochs[0]].copy()
        if len(epochs)>1:
            for name, value in state.items():
                if value.is_floating_point():
                    state[name] = torch.stack([states[e][name] for e in epochs]).mean(0)
        model.load_state_dict(state)
    for tag, epochs in choices.items():
        apply(epochs)
        p = predict(model, data, np.flatnonzero(early), max_candidates=CAP, max_feeds=MAX_FEEDS)
        ne = n[early]
        scores[tag] = float(ndcg_per_feed(p[early[rows]], data.targets[early[rows]], ne.cumsum()-ne, ne).mean())
    best = max(scores, key=scores.get)
    (dest/"selection.json").write_text(json.dumps(dict(selected=best if average else int(best), early=scores, feeds=int(early.sum()),
            source_feeds=len(left)), indent=2)+"\n")
    print("Selected on early", best, scores, flush=True)
    apply(choices[best])
    if average:
        torch.save(model.state_dict(),dest/"selected.pt")
    for split in ("val","test"):
        previous=NATIVE/f"distilled/two-epochs/early-{split}.npy"
        decision=NATIVE/"distilled/two-epochs/selection.json"
        if average and previous.exists() and str(json.loads(decision.read_text())["selected"])==best:
            write_array(dest/f"early-{split}.npy",np.load(previous))
            continue
        if split == "test":
            data = dataset(split)
        v = predict(model, data, max_candidates=CAP, max_feeds=MAX_FEEDS)
        if v.shape != (data.n_candidates,) or not np.isfinite(v).all():
            raise ValueError("Invalid predictions")
        write_array(dest/f"early-{split}.npy",v)
        del data
    run("student_averaged" if average else "student_preview")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early-average", action="store_true")
    main(parser.parse_args().early_average)
