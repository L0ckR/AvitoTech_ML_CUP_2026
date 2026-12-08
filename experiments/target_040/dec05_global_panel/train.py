"""Fit source-only nested LambdaMART arms with one common, disjoint position correction."""

import gc
import json
import numpy as np
import lightgbm as lgb
from avito_ranker.data.flatten import rows_of_feeds
from ..dec04_exposure import fit
from ..dec05_e125_packed.panel import json_out
from ..fdx_pilot.train import write_array
from .panel import ARMS, OUT, STORE

CONFIG = dict(
    objective="lambdarank",
    label_gain=[0, 1],
    lambdarank_truncation_level=80,
    num_leaves=45,
    min_data_in_leaf=140,
    learning_rate=0.065,
    max_bin=95,
    feature_fraction=0.88,
    lambda_l2=4,
    num_threads=2,
    force_col_wise=True,
    verbosity=-1,
    seed=4837,
    deterministic=True,
)
ROUNDS = 96


def offset_table(n, p, positions, y):
    # Reuse the published smoothing and bins, then apply one fixed surface to every arm.
    _, rec = fit.offsets(n, p, positions, y)
    clicks = np.asarray(rec["click"])
    counts = np.asarray(rec["count"])
    pop = (clicks.sum(axis=0) + 3) / (counts.sum(axis=0) + 100)
    prob = np.clip((clicks + 100 * pop) / (counts + 100), 0.0001, 0.9999)
    return np.log(prob / (1 - prob)), rec


def run(scales=("-8k", ""), splits=("val", "test")):
    with np.load(STORE / "train/roster.npz") as f:
        ids = f["ids"]
        starts = f["starts"]
        y = f["labels"]
        pos = f["positions"]
        p = f["p"]
    sizes = np.diff(starts)
    names = json.loads((STORE / "train/info.json").read_text())
    features = names["features"]
    x = np.load(STORE / "train/x.npy", mmap_mode="r")

    def take(name):
        group = np.load(OUT / f"{name}-fidx.npy")
        ix = np.searchsorted(ids, group)
        np.testing.assert_array_equal(ids[ix], group)
        return ix, rows_of_feeds(starts[ix], sizes[ix])

    ix, rr = take("offset-calibration")
    table, record = offset_table(sizes[ix], p[ix], pos[rr], y[rr])
    json_out(
        OUT / "offset.json",
        dict(
            exposure=record,
            calibration_clicks=int(y[rr].sum()),
            calibration_rows=len(rr),
            parameters=CONFIG,
            trees=ROUNDS,
            features=features,
        ),
    )
    for scale in scales:
        for arm in ARMS:
            name = arm + scale
            path = OUT / f"{name}.lgb"
            if path.exists():
                continue
            si, rows = take(name)
            n = sizes[si]
            source = fit.prepare_x(x, names, rows)
            base = table[
                np.repeat(np.digitize(n, fit.SIZE_BINS), n),
                np.digitize(pos[rows], fit.POS_BINS),
            ]
            ds = lgb.Dataset(
                source, label=y[rows], init_score=base, group=n, feature_name=features
            )
            print("fit", name, len(n), len(rows), flush=True)
            model = lgb.train(CONFIG, ds, num_boost_round=ROUNDS)
            tmp = path.with_suffix(".pending")
            model.save_model(tmp)
            tmp.replace(path)
            del ds, source, model
            gc.collect()
    del x
    for split in splits:
        area = fit.OUT / split
        s_info = json.loads((area / "info.json").read_text())
        assert s_info["features"] == features
        x = fit.prepare_x(np.load(area / "x.npy", mmap_mode="r"), s_info)
        for arm in ARMS:
            for scale in scales:
                name = arm + scale
                if (OUT / f"{name}-{split}.npy").exists():
                    continue
                model = lgb.Booster(model_file=str(OUT / f"{name}.lgb"))
                prediction = model.predict(x, num_threads=2).astype("f4")
                assert np.isfinite(prediction).all()
                write_array(OUT / f"{name}-{split}.npy", prediction)
        del x
        gc.collect()
        print("predicted", split, flush=True)


if __name__ == "__main__":
    run()
