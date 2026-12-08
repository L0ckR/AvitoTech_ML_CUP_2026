"""Build the preregistered close-context ensemble using the confirmed Public submission as base."""

import json
import tempfile
from pathlib import Path
import numpy as np
import polars as pl
from .data import HERE, WORK, H, NH, embeddings
from .model import torch, SetRanker
from .official import data, score
from ..choice_expert.evaluate import (
    components,
    centered,
    FIT_END,
    TUNE_END,
    ranked_metrics,
)
from ..exact_covisits.recent.release import OUT as PUBLIC, choice
from evaluate import write_submission

TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test")
KEY = ["feed_id", "item_id"]
OUTPUT = HERE / "submission-masked-slate-neighbors-control.parquet"


def test():
    d = (
        pl.scan_parquet(str(TEST / "impressions/*.parquet"))
        .select(
            "feed_id",
            "item_id",
            "item_id__embedding_idx",
            "category_id",
            "user_embedding",
            *(pl.col(k).list.head(NH) for k in H),
        )
        .sort("feed_id")
        .collect()
    )
    cand = (
        d.select("feed_id", "item_id", "item_id__embedding_idx", "category_id")
        .explode("item_id", "item_id__embedding_idx", "category_id")
        .sort(KEY)
    )
    f = cand["feed_id"].to_numpy()
    st, n = components(f)
    N = len(st)
    W = int(n.max())
    bank = embeddings(TEST)
    ix = cand["item_id__embedding_idx"].to_numpy()
    x = bank[ix.clip(0)]
    x[ix < 0] = 0

    def matrix(a, g, j, sz, fill):
        out = np.full(sz, fill, dtype=a.dtype)
        out[g, j] = a
        return torch.from_numpy(out).cuda()

    g = np.repeat(np.arange(N), n)
    jj = np.arange(len(f)) - st[g]
    pack = dict(
        v=matrix(x, g, jj, (N, W, 128), 0),
        c=matrix(cand["category_id"].to_numpy(), g, jj, (N, W), -2),
        y=torch.zeros((N, W), device="cuda"),
        b=torch.zeros((N, W), device="cuda"),
    )
    hp = (
        d.with_row_index("q")
        .select("q", *H)
        .explode(H)
        .filter(pl.col(H[0]).is_not_null())
    )
    hq = hp["q"].to_numpy()
    hs = np.r_[0, np.bincount(hq, minlength=N).cumsum()]
    hj = np.arange(len(hq)) - hs[hq]
    ix = hp[H[0]].to_numpy()
    x = bank[ix.clip(0)]
    x[ix < 0] = 0
    pack.update(
        hv=matrix(x, hq, hj, (N, NH, 128), 0),
        hc=matrix(hp[H[1]].to_numpy(), hq, hj, (N, NH), -2),
        ha=matrix(hp[H[2]].to_numpy(), hq, hj, (N, NH), -1),
        u=torch.from_numpy(
            d["user_embedding"].explode().to_numpy().reshape(-1, 128).copy()
        ).cuda(),
    )
    return dict(f=f, st=st, n=n, pack=pack), cand.select(KEY)


def main():
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(2)
    results = json.loads((HERE / "nearby-results.json").read_text())
    w = results["weights"]["close_real_adapted"]
    m = SetRanker().cuda()
    m.load_state_dict(torch.load(WORK / "close_real-random.pt", weights_only=True))

    def apply(b, signal, st, n):
        return (
            w["base"] * b.astype("f8")
            + w["expert"] * centered(signal.astype("f8"), st, n) / w["scale"]
        ).astype("f4")

    val = data()
    sig = score(m, val)
    cached = np.load(WORK / "close_real-scores.npz")["adapted"]
    err = float(np.abs(sig - cached).max())
    assert err < 2e-5
    pred = apply(val["b"], sig, val["st"], val["n"])
    replay = {}
    for name, mask in [
        ("early", (val["t"] > FIT_END) & (val["t"] <= TUNE_END)),
        ("late", val["t"] > TUNE_END),
    ]:
        f, i, y = [val[k][mask] for k in ("f", "i", "y")]
        s = float(ranked_metrics(pred[mask], f, i, y)[0].mean())
        expect = results["waves"][name]["models"]["close_real_adapted"]["ndcg"]
        np.testing.assert_allclose(s, expect, rtol=0, atol=1.0e-6)
        replay[name] = s
    del val
    test_data, keys = test()
    sig = score(m, test_data)
    ref = json.loads((PUBLIC.parent / "submission.json").read_text())
    assert choice.digest(PUBLIC) == ref["sha256"]
    base = pl.read_parquet(PUBLIC).sort(KEY)
    assert base.select(KEY).equals(keys.cast(base.select(KEY).schema))
    new = apply(base["score"].to_numpy(), sig, test_data["st"], test_data["n"])
    with tempfile.NamedTemporaryFile(
        dir=HERE, suffix=".parquet", delete=False
    ) as handle:
        temp = Path(handle.name)
    try:
        write_submission(
            keys.with_columns(pl.Series("score", new)), choice.TEMPLATE, temp
        )
        back = pl.read_parquet(temp)
        template = pl.read_parquet(choice.TEMPLATE)
        assert back.schema == template.schema == choice.SCHEMA and back.select(
            KEY
        ).equals(template.select(KEY))
        np.testing.assert_array_equal(back.sort(KEY)["score"].to_numpy(), new)
        temp.replace(OUTPUT)
    finally:
        temp.unlink(missing_ok=True)

    def order(s):
        return np.lexsort((keys["item_id"].to_numpy(), -s, test_data["f"]))

    orig = order(base["score"].to_numpy())
    now = order(new)
    st, n = test_data["st"], test_data["n"]
    card = dict(
        file=OUTPUT.name,
        sha256=choice.digest(OUTPUT),
        base_sha256=ref["sha256"],
        rows=len(keys),
        feeds=len(n),
        changed_top1=int((orig[st] != now[st]).sum()),
        changed_order=int(
            np.add.reduceat((orig != now).astype("i4"), st).astype("?").sum()
        ),
        validation_embedding_replay_max=err,
        replay=replay,
        coefficient=w,
        public_result=None,
    )
    (HERE / "submission.json").write_text(json.dumps(card, indent=2) + "\n")
    print(card)


if __name__ == "__main__":
    main()
