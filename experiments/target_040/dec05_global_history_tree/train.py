"""Fit the same 96-tree source model with count-only, rewired, or actual global histories."""

import gc
import json
import numpy as np
import lightgbm as lgb
from avito_ranker.data.flatten import rows_of_feeds
from ..dec04_exposure import fit
from ..dec05_global_panel.panel import OUT as TREE, STORE
from ..dec05_global_panel.target import source_inputs
from ..dec05_global_panel.train import CONFIG, ROUNDS
from ..fdx_pilot.train import write_array
from .features import ARMS, OUT, NAMES

MODES = ("pop", "shuffled", "true")


def extras(split, ids=None):
    true = np.load(OUT / f"{split}-true.npy", mmap_mode="r")
    fake = np.load(OUT / f"{split}-shuffled.npy", mmap_mode="r")
    if ids is None:
        return true, fake
    with np.load(OUT / f"{split}-roster.npz") as f:
        source = f["ids"]
        starts = f["starts"]
        ix = np.searchsorted(source, ids)
        np.testing.assert_array_equal(source[ix], ids)
        rows = rows_of_feeds(starts[ix], np.diff(starts)[ix])
    return true[rows], fake[rows]


def matrix(base, true, fake, mode):
    result = np.empty((len(base), base.shape[1] + len(NAMES)), "f4")
    result[:, : base.shape[1]] = base
    hist = result[:, base.shape[1] :]
    np.log1p(true, out=hist)
    if mode == "pop":
        hist[:, [0, 2]] = 0.0
    if mode == "shuffled":
        hist[:, [0, 2]] = np.log1p(fake)
    return result


def main():
    names = json.loads((STORE / "train/info.json").read_text())["features"] + list(
        NAMES
    )
    for arm in ARMS:
        area = OUT / arm
        area.mkdir(exist_ok=True)
        base, y, n, offset = source_inputs(arm, False)
        ids = np.load(TREE / f"{arm}-fidx.npy")
        true, fake = extras("train", ids)
        for mode in MODES:
            path = area / f"{mode}.lgb"
            if path.exists():
                continue
            print("fit", arm, mode, len(ids), len(y), flush=True)
            x = matrix(base, true, fake, mode)
            ds = lgb.Dataset(x, label=y, group=n, feature_name=names, init_score=offset)
            m = lgb.train(CONFIG, ds, num_boost_round=ROUNDS)
            assert m.current_iteration() == ROUNDS
            work = path.with_suffix(".pending")
            m.save_model(work)
            work.replace(path)
            del ds, m, x
            gc.collect()
        del base, y, n, offset, true, fake
        gc.collect()
    for split in ("val", "test"):
        loc = fit.OUT / split
        input_names = json.loads((loc / "info.json").read_text())
        raw = np.load(loc / "x.npy", mmap_mode="r")
        true, fake = extras(split)
        for arm in ARMS:
            area = OUT / arm
            for mode in MODES:
                end = area / f"{mode}-{split}.npy"
                if end.exists():
                    continue
                m = lgb.Booster(model_file=str(area / f"{mode}.lgb"))
                prediction = np.empty(len(raw), "f4")
                for i in range(0, len(raw), 131072):
                    sl = slice(i, i + 131072)
                    piece = matrix(
                        fit.prepare_x(raw[sl], input_names), true[sl], fake[sl], mode
                    )
                    prediction[sl] = m.predict(piece, num_threads=2)
                assert np.isfinite(prediction).all()
                write_array(end, prediction)
        print("predicted", split, flush=True)


if __name__ == "__main__":
    main()
