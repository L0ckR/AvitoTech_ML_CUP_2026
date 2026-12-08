"""Add the four soft co-visitation features to the identical global count-and-exact-history ranker."""

import gc
import json
import numpy as np
import lightgbm as lgb
from avito_ranker.data.flatten import rows_of_feeds
from ..dec04_exposure import fit
from ..dec05_global_history_tree.features import (
    ARMS,
    OUT as EXACT,
    NAMES as EXACT_NAMES,
)
from ..dec05_global_history_tree.train import extras as exact_arrays
from ..dec05_global_panel.panel import OUT as TREE, STORE
from ..dec05_global_panel.target import source_inputs
from ..dec05_global_panel.train import CONFIG, ROUNDS
from ..fdx_pilot.train import write_array
from .features import NAMES, OUT

MODES = ("shuffled", "true")


def combine(base, exact, semantic):
    d = np.empty((len(base), base.shape[1] + len(EXACT_NAMES) + len(NAMES)), "f4")
    d[:, : base.shape[1]] = base
    np.log1p(exact, out=d[:, base.shape[1] : base.shape[1] + len(EXACT_NAMES)])
    d[:, -len(NAMES) :] = semantic
    return d


def train():
    names = (
        json.loads((STORE / "train/info.json").read_text())["features"]
        + list(EXACT_NAMES)
        + list(NAMES)
    )
    for arm in ARMS:
        area = OUT / arm
        area.mkdir(exist_ok=True)
        base, y, n, offset = source_inputs(arm, False)
        ids = np.load(TREE / f"{arm}-fidx.npy")
        exact, _ = exact_arrays("train", ids)
        with np.load(EXACT / "train-roster.npz") as rr:
            allids = rr["ids"]
            iv = np.searchsorted(allids, ids)
            np.testing.assert_array_equal(allids[iv], ids)
            starts = rr["starts"]
            np.testing.assert_array_equal(np.diff(starts)[iv], n)
            rows = rows_of_feeds(starts[iv], n)
        for mode in MODES:
            path = area / f"{mode}.lgb"
            if path.exists():
                continue
            add = np.load(OUT / f"train-{mode}.npy", mmap_mode="r")[rows]
            x = combine(base, exact, add)
            ds = lgb.Dataset(x, label=y, group=n, feature_name=names, init_score=offset)
            print("fit", arm, mode, len(ids), len(y), flush=True)
            m = lgb.train(CONFIG, ds, num_boost_round=ROUNDS)
            assert m.current_iteration() == ROUNDS
            work = path.with_suffix(".pending")
            m.save_model(work)
            work.replace(path)
            del m, x, add, ds
            gc.collect()
        del base, y, n, offset, exact
        gc.collect()
    for split in ("val", "test"):
        loc = fit.OUT / split
        input_names = json.loads((loc / "info.json").read_text())
        raw = np.load(loc / "x.npy", mmap_mode="r")
        exact = np.load(EXACT / f"{split}-true.npy", mmap_mode="r")
        for arm in ARMS:
            dest = OUT / arm
            for mode in MODES:
                end = dest / f"{mode}-{split}.npy"
                if end.exists():
                    continue
                semantic = np.load(OUT / f"{split}-{mode}.npy", mmap_mode="r")
                m = lgb.Booster(model_file=str(dest / f"{mode}.lgb"))
                prediction = np.empty(len(raw), "f4")
                for i in range(0, len(raw), 131072):
                    sl = slice(i, i + 131072)
                    piece = combine(
                        fit.prepare_x(raw[sl], input_names), exact[sl], semantic[sl]
                    )
                    prediction[sl] = m.predict(piece, num_threads=2)
                assert np.isfinite(prediction).all()
                write_array(end, prediction)
        print("predicted", split, flush=True)


if __name__ == "__main__":
    train()
