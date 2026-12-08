"""Fit the same listwise readout on frozen sequence similarities for every encoder."""

import argparse
import json

import numpy as np
from avito_ranker.data.flatten import read_feeds, read_flat
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.finetune import check_folds, user_folds

from ..dec04_signal.fit import center, fit
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import write_array
from .train import OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder")
    parser.add_argument("--anchor", default=str(OUT / "source-{split}.npy"))
    parser.add_argument(
        "--tag", default="content", help="Short name for the frozen offset"
    )
    parser.add_argument("--features", default="sequence", help="Column file suffix")
    parser.add_argument("--receipt", default="pretrain.json")
    args = parser.parse_args()
    folder = OUT.parent / args.encoder
    out = folder / ("probe-" + args.tag)
    out.mkdir(exist_ok=True)
    val, train, waves = temporal_split()
    n = val["M"].to_numpy()
    off = val["cand_off"].to_numpy()
    y = read_flat("val", "cand_target")
    test_sizes = read_feeds("test")["M"].to_numpy()
    base, test = [np.load(args.anchor.format(split=s)) for s in ("val", "test")]
    x, xt = [
        center(np.load(folder / f"{s}-{args.features}.npy", mmap_mode="r"), sizes)
        for s, sizes in [("val", n), ("test", test_sizes)]
    ]
    assert len(x) == len(y) == len(base) and len(xt) == len(test)
    baseline = ndcg_per_feed(base, y, off, n)
    folds = user_folds(val["user_id"].to_numpy(), 5)
    check_folds(val["user_id"].to_numpy(), folds)
    held = waves["early"] | waves["late"]
    receipt = {
        "encoder": str(folder / args.receipt),
        "anchor": args.anchor,
        "features": args.features,
    }
    for mode, splits in [("temporal", [(train, np.flatnonzero(held))]), ("oof", folds)]:
        v = base.copy()
        t = test.copy()
        coeff = []
        for train_feeds, valid in splits:
            mask = np.zeros(len(n), bool)
            mask[train_feeds] = True
            w = fit(x, base, y, n, mask).astype("f4")
            coeff.append(w.tolist())
            mask[:] = False
            mask[valid] = True
            rows = np.repeat(mask, n)
            v[rows] += x[rows] @ w
            t += (xt @ w) / len(splits)
        scores = ndcg_per_feed(v, y, off, n)
        panels = (
            waves if mode == "temporal" else {"all": np.ones(len(n), bool), **waves}
        )
        receipt[mode] = {
            "weights": coeff,
            "scores": {
                name: {
                    "ndcg": float(scores[use].mean()),
                    "delta": float((scores - baseline)[use].mean()),
                }
                for name, use in panels.items()
            },
        }
        assert np.isfinite(t).all() and np.isfinite(v).all()
        write_array(out / (mode + "-val.npy"), v)
        write_array(out / (mode + "-test.npy"), t)
        print(mode, receipt[mode]["scores"], flush=True)
    (out / "metrics.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
