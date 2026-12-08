"""Fuse 64 set-recovery activations into both complete production transformers."""

import argparse
import json
import hashlib
import sys
import time
from .model import torch, SetRanker

sys.path.append(
    "/home/lockr/projects/FrankenML_AlphaFuture2026/.venv/lib/python3.12/site-packages"
)
import numpy as np
import polars as pl
from neural_model import HistoryRanker, ranking_loss
from .official import data, batches, evaluate_batch
from .data import HERE, WORK
from ..r02_tuning.run import (
    setup,
    prepare_batch,
    ANCHOR,
    R02,
    KEY,
    FIT_END,
    TUNE_END,
    schedule,
    FULL,
)
from ..choice_expert.evaluate import ranked_metrics, official_scorer, components
from ..graph_tokens_full.evaluate import map_to_archive
from ..graph_tokens_full.data import WORK as GRAPH
from ..exact_covisits.recent.release import depths

ARMS = ["close_real", "close_sham", "direct", "zero"]
SEEDS = [42, 666]


@torch.inference_mode()
def inputs():
    z = data()
    n = z["n"]
    st = z["st"]
    for arm in ARMS[:-1]:
        m = SetRanker().cuda().eval()
        m.load_state_dict(torch.load(WORK / (arm + "-action.pt"), weights_only=True))
        features = np.empty((len(z["f"]), 64), "f2")
        cache = []
        m.decode.register_forward_hook(
            lambda module, args, output: cache.append(output)
        )
        for ix in batches(np.arange(len(n)), n, 32):
            _, valid, *_ = evaluate_batch(m, z["pack"], ix, n)
            v = cache.pop().float()
            v = (
                v
                - (v * valid[:, :, None]).sum(1, keepdim=True)
                / valid.sum(1)[:, None, None]
            )
            row = np.concatenate([np.arange(st[q], st[q] + n[q]) for q in ix])
            features[row] = v[valid].half().cpu().numpy()
        # The roster match below establishes precisely which rows supplied moments.
        # 5,023 inner train + 2,507 tune; 3 buyers omitted at the internal boundary.
        # Reconstruct the enclosing full pre-wave roster in the common official input.
        from ..organic_choices.evaluate import baselines

        raw, fit, _, _, _ = baselines()
        assert (
            raw.select("feed_id", "item_id", "target").equals(
                pl.DataFrame(dict(feed_id=z["f"], item_id=z["i"], target=z["y"]))
            )
            and len(np.unique(z["f"][fit])) == 7533
        )
        scale = np.maximum(np.sqrt((features[fit].astype("f4") ** 2).mean(0)), 0.002)
        for k in range(0, len(features), 65536):
            features[k : k + 65536] = np.clip(features[k : k + 65536] / scale, -8, 8)
        assert np.isfinite(features).all()
        np.save(WORK / (arm + "-hidden.npy"), features)
        print("written", arm, features.shape, scale.min(), scale.max(), flush=True)


class Fusion(HistoryRanker):
    def __init__(self, p):
        super().__init__(**p["model_params"])
        self.load_state_dict(p["state_dict"], strict=True)
        self.proj = torch.nn.Linear(64, self.item.out_features, bias=False)
        torch.nn.init.zeros_(self.proj.weight)
        self.encoder.register_forward_pre_hook(self.inject)

    def inject(self, mod, inputs):
        (tokens,) = inputs
        width = self.features.shape[1]
        extra = self.proj(self.features.to(self.proj.weight.dtype)).to(tokens.dtype)
        return (torch.cat([tokens[:, :-width], tokens[:, -width:] + extra], dim=1),)

    def forward(self, b):
        self.features = b["set_features"]
        try:
            return super().forward(b)
        finally:
            del self.features


def getbatch(z, ids, features):
    b, _ = prepare_batch(z, ids, False)
    d = z["data"]
    n = b["candidate_padding"].shape[1]
    if features is not None:
        start = d.offsets[ids]
        j = np.arange(n)[None, :]
        ix = np.minimum(start[:, None] + j, len(d.keys) - 1)
        feats = features[torch.from_numpy(ix).cuda()].masked_fill(
            b["candidate_padding"].cuda()[:, :, None], 0.0
        )
    else:
        feats = torch.zeros((len(ids), n, 64), dtype=torch.float16, device="cuda")
    return {**{k: v.cuda() for k, v in b.items()}, "set_features": feats}


@torch.inference_mode()
def eval_model(z, m, features, ids):
    m.eval()
    d = z["data"]
    sz = np.diff(d.offsets)
    h = np.diff(d.history_offsets)
    out = np.full(len(d.keys), np.nan, "f4")
    pp = ids[np.lexsort((sz[ids], h[ids] // 32, sz[ids] // 32))]
    for off in range(0, len(pp), 32):
        ix = pp[off : off + 32]
        b = getbatch(z, ix, features)
        values = m(b)[~b["candidate_padding"]].float().cpu().numpy()
        r = np.concatenate([np.arange(d.offsets[j], d.offsets[j + 1]) for j in ix])
        out[r] = values
    return out[z["src"]]


def one(z, arm, seed, features):
    torch.manual_seed(seed)
    p = torch.load(
        ANCHOR.parent.parent / f"seed-{seed}/pretrained.pt",
        weights_only=True,
        map_location="cpu",
    )
    plan = schedule(z["data"], z["final_train"], FULL, seed)
    m = Fusion(p).cuda()
    if features is not None:
        ix = z["final_hold"][:7]
        m.eval()
        actual = eval_model(z, m, features, ix)
        blank = eval_model(z, m, None, ix)
        keep = np.isfinite(actual)
        assert np.array_equal(actual[keep], blank[keep])
    st = time.monotonic()
    opt = torch.optim.AdamW(
        [
            dict(params=[v for k, v in m.named_parameters() if k != "proj.weight"]),
            dict(params=m.proj.parameters(), lr=0.0005),
        ],
        lr=0.0001,
        weight_decay=0.01,
    )
    m.train()
    for step, ids in enumerate(plan):
        opt.zero_grad(set_to_none=True)
        for j in range(0, len(ids), 16):
            torch.manual_seed(seed * 10_000_000 + step * 4 + j // 16)
            ix = ids[j : j + 16]
            b = getbatch(z, ix, features)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score = m(b)
                loss = ranking_loss(
                    score, b["target"], b["candidate_padding"], kind="listnet"
                )
            (loss * len(ix) / len(ids)).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    w = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    chg = sum(not torch.equal(w[k], v) for k, v in p["state_dict"].items())
    assert chg == 46
    norm = float(w["proj.weight"].norm())
    assert (norm == 0) == (arm == "zero")
    torch.save(w, WORK / f"attention-{arm}-{seed}.pt")
    out = eval_model(z, m, features, z["final_hold"])
    sel = np.isfinite(out)
    assert np.array_equal(sel, z["tt"] > FIT_END)
    np.save(WORK / f"attention-{arm}-{seed}.npy", out)
    report = dict(
        seed=seed,
        arm=arm,
        changed_native=chg,
        projection_norm=norm,
        steps=len(plan),
        visits=int(plan.size),
        size=len(np.unique(plan)),
        order_sha256=hashlib.sha256(
            z["data"].feeds["feed_id"].to_numpy()[plan.ravel()].astype("<i8").tobytes()
        ).hexdigest(),
        seconds=time.monotonic() - st,
    )
    if arm == "zero":
        prior = np.load(GRAPH / f"pred-{seed}-zero.npy")
        err = np.abs(prior[sel] - out[sel])
        report["independent_zero_mean"] = float(err.mean())
        report["independent_zero_max"] = float(err.max())
    print("fit", report, flush=True)
    return report


def report(z):
    out = {}
    held = z["tt"] > FIT_END
    archive = {}
    for seed in SEEDS:
        r = pl.read_parquet(R02 / f"seed-{seed}/validation_predictions.parquet").sort(
            KEY
        )
        ref = z["raw"].filter(pl.Series(held)).select(*KEY, "target")
        assert r.select(*KEY, "target").cast(ref.schema).equals(ref)
        archive[seed] = np.full(len(held), np.nan, "f4")
        archive[seed][held] = r["score"].to_numpy()
    for wave, sel in [
        ("early", held & (z["tt"] <= TUNE_END)),
        ("late", z["tt"] > TUNE_END),
    ]:
        f, i, b, y = [z[k][sel] for k in ["feed", "it", "base", "y"]]
        st, n = components(f)
        direct = {}
        mapped = {}
        for a in ARMS:
            mapped[a] = {
                s: map_to_archive(
                    np.load(WORK / f"attention-{a}-{s}.npy")[sel], archive[s][sel], f, i
                )
                for s in SEEDS
            }
        sc = {"base": b}
        for a in ARMS:
            for mode in ["pure", "replace"]:
                sc[mode + "_" + a] = (
                    b.astype(float)
                    + sum(
                        (
                            mapped[a][s].astype(float)
                            - (mapped["zero"][s] if mode == "pure" else archive[s][sel])
                        )
                        / 3
                        for s in SEEDS
                    )
                ).astype("f4")
        met = {}
        rt = depths(b, f, i, y)
        for k, s in sc.items():
            nd, top = ranked_metrics(s, f, i, y)
            np.testing.assert_allclose(
                nd.mean(),
                official_scorer()(pl.DataFrame(dict(feed_id=f, target=y, score=s)))[
                    "ndcg"
                ],
                atol=1e-12,
                rtol=0,
            )
            met[k] = nd, top
        for k, (nd, top) in met.items():
            diff = nd - met["base"][0]
            rank = depths(sc[k], f, i, y)
            direct[k] = dict(
                full=float(nd.mean()),
                delta=float(diff.mean()),
                first_fixed=int(((y[top] > 0) & (y[met["base"][1]] == 0)).sum()),
                first_lost=int(((y[top] == 0) & (y[met["base"][1]] > 0)).sum()),
                deep_to_top10=int(((rt > 30) & (rank <= 10) & (y > 0)).sum()),
                top10_to_deep=int(((rt <= 10) & (rank > 30) & (y > 0)).sum()),
                lengths={
                    name: float(diff[kk].mean())
                    for name, kk in [
                        ("short", n <= 50),
                        ("mid", (n > 50) & (n < 120)),
                        ("long", n >= 120),
                    ]
                },
            )
            if k.endswith("close_real"):
                for a in ["direct", "close_sham"]:
                    direct[k]["delta_vs_" + a] = float(
                        (nd - met[k.replace("close_real", a)][0]).mean()
                    )
        out[wave] = direct
    (HERE / "attention-results.json").write_text(json.dumps(out, indent=2) + "\n")
    print({k: v["pure_close_real"] for k, v in out.items()}, flush=True)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    args = argparse.ArgumentParser()
    args.add_argument("mode", choices=["inputs", "fit", "all"])
    arg = args.parse_args()
    if arg.mode in ["all", "inputs"]:
        inputs()
    if arg.mode not in ["fit", "all"]:
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    z = setup()
    stats = []
    for arm in ["zero", "direct", "close_real", "close_sham"]:
        feats = None
        if arm != "zero":
            ordered = np.load(WORK / (arm + "-hidden.npy"), mmap_mode="r")
            order = np.argsort(z["src"])
            feats = torch.from_numpy(ordered[order]).cuda()
        for seed in SEEDS:
            path = WORK / f"attention-audit-{arm}-{seed}.json"
            if path.exists() and (WORK / f"attention-{arm}-{seed}.npy").exists():
                stats.append(json.loads(path.read_text()))
                continue
            result = one(z, arm, seed, feats)
            stats.append(result)
            path.write_text(json.dumps(result) + "\n")
        del feats
    (HERE / "attention-training.json").write_text(json.dumps(stats, indent=2) + "\n")
    report(z)


if __name__ == "__main__":
    main()
