"""Export the archived FDX representations for the two matched source cohorts."""

import json

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model.config import RankerConfig

from ..dec04_readout import encode, ridge
from ..fdx_pilot.large_subset import compact_subset

COHORTS = ridge.HOST / "dec05_source_val_mix"
OUT = ridge.HOST / "dec05_source_readout"


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    paths = [COHORTS / f"{name}-fidx.npy" for name in ("random", "ordered")]
    random, ordered = map(np.load, paths)
    ids = np.sort(np.r_[random, ordered])
    assert len(np.unique(ids)) == 8800 and len(random) == len(ordered) == 4400
    meta = read_feeds("train")
    val, test = [read_feeds(s) for s in ("val", "test")]
    banned = np.r_[val["user_id"].to_numpy(), test["user_id"].to_numpy()]
    assert not np.isin(meta["user_id"].to_numpy()[ids], banned[banned > 0]).any()
    sizes = meta["M"].to_numpy()[ids]
    r = np.isin(ids, random)
    np.testing.assert_array_equal(np.sort(sizes[r] // 10), np.sort(sizes[~r] // 10))
    file = encode.SRC / "fdx.pt"
    state = torch.load(file, map_location="cpu", weights_only=True)
    config = RankerConfig.from_dict(state["config"])
    data = compact_subset(
        meta, ids, config.view, "cpu", state["max_history"], scattered=True
    )
    assert data.domain_mix is None
    np.testing.assert_array_equal(data.feed_sizes, sizes)
    print("prepared", len(ids), data.n_candidates, flush=True)
    np.savez(
        OUT / "source.npz", ids=ids, n=sizes, random=r, y=data.targets.astype("i1")
    )
    encode.encode(
        "fdx", "train", torch.device("cpu"), 0, data=data, output=OUT, save_logits=True
    )
    tok = np.load(OUT / "fdx-train.npy", mmap_mode="r")
    raw = np.load(OUT / "fdx-train-logits.npy")
    assert np.isfinite(raw).all() and np.isfinite(tok).all()
    np.testing.assert_array_equal(tok[:, 0], raw.astype("f2"))
    report = {
        "backbone_sha256": ridge.digest(file),
        "matched_rosters": {p.stem: ridge.digest(p) for p in paths},
        "train_tokens_sha256": ridge.digest(OUT / "fdx-train.npy"),
        "train_logits_sha256": ridge.digest(OUT / "fdx-train-logits.npy"),
        "n": len(ids),
        "rows": data.n_candidates,
        "banned_buyer_overlap": 0,
    }
    (OUT / "tokens.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
