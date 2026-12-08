"""Independently replay event similarities from raw item vectors and frozen training-stage weights."""

import json
import numpy as np
import torch
from torch.nn.functional import normalize
from ..item_pair_towers.evaluate import load_model
from ..market.graph import RAW_TRAIN, RAW_VAL, embeddings
from .stage import WORK, HERE


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    result = {}
    for split, root in [("source", RAW_TRAIN), ("val", RAW_VAL)]:
        folder = WORK / split
        load = lambda k: np.load(folder / (k + ".npy"), mmap_mode="r")
        h = load("hist_idx")
        c = load("cand_idx")
        st = np.cumsum(load("size"))
        rng = np.random.default_rng(381)
        rows = rng.choice(len(c), size=5000, replace=False)
        col = rng.integers(32, size=len(rows))
        hi = h[np.searchsorted(st, rows, side="right"), col]
        ci = c[rows]
        emb = embeddings(root)
        s = load("sim")[rows, :, col]
        hu = torch.from_numpy(emb[np.maximum(hi, 0)].astype("f4"))
        cu = torch.from_numpy(emb[np.maximum(ci, 0)].astype("f4"))
        mask = (
            (hi >= 0)
            & (ci >= 0)
            & (hi != ci)
            & np.any(hu.numpy() != 0, axis=1)
            & np.any(cu.numpy() != 0, axis=1)
        )
        assert np.array_equal(np.all(s == -128, axis=1), ~mask)
        h = hu[mask]
        c = cu[mask]
        expected = [(normalize(h, dim=1) * normalize(c, dim=1)).sum(1).numpy()]
        for arm in ("real", "sham"):
            model = load_model("neural2", arm, "cpu")
            expected.extend(
                [
                    (model.encode(h, 0) * model.encode(c, 1)).sum(1).numpy(),
                    (model.encode(h, 1) * model.encode(c, 0)).sum(1).numpy(),
                ]
            )
        expected = np.column_stack(expected)
        err = abs(s[mask].astype("f4") / 127 - expected)
        assert err.max() < 0.0055, err.max()
        result[split] = dict(
            events=len(hi),
            valid=int(mask.sum()),
            max_abs_per_channel=err.max(0).tolist(),
        )
    (HERE / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
