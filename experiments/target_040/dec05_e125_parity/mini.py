"""Refit the existing relevance head on identical capped source slates with alternative per-feed weights."""

import gc
import time
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.optimize import minimize
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_neural.archive_model import ArchiveRanker, cap_candidates
from ..dec04_neural.content import RAW
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot import blend, verify
from ..dec04_stack import scores
from .archive import SRC, OUT, save

RIDGE = 0.20
SEED = 55143


def features(split, net, idx):
    target = OUT / f"mini-{split}.npz"
    if target.is_file():
        return
    device = next(net.parameters()).device
    ds = read_feeds(split)
    if split == "train":
        good = read_feeds("val")["user_id"].to_numpy()
        te = read_feeds("test")["user_id"].to_numpy()
        ban = np.r_[good[good > 0], te[te > 0]]
        if np.isin(ds["user_id"].to_numpy()[idx], ban).any():
            raise ValueError("Source overlaps a known eval buyer")
        data = compact_subset(ds, idx, RAW, torch.device("cpu"), 256, scattered=True)
        n = data.feed_sizes.astype("i8").clip(max=128)
    else:
        count = int(ds["M"].sum())
        with patch(
            "avito_ranker.data.loader._inputs_on_device",
            return_value=torch.empty((count, 0), dtype=torch.float16),
        ):
            data = load_split(split, RAW, "cpu", 256)
        n = data.feed_sizes.astype("i8")
    o = n.cumsum() - n
    x = np.empty((n.sum(), 128), "f2")
    raw = np.full(n.sum(), np.nan, "f4")
    y = np.zeros(n.sum(), "i1")
    pos = np.zeros(n.sum(), "i2")
    captured = {}

    def hook(m, args):
        captured["x"] = args[0]

    h = net.ranker.head[-1].register_forward_pre_hook(hook)
    torch.manual_seed(SEED)
    with torch.inference_mode():
        for group in data.plan_batches(np.arange(len(n)), 1400, 24):
            b = data.gather(group, with_positions=split == "train")
            if split == "train":
                cap_candidates(b)
            mask = b.candidate_mask
            fields = dict(
                c_vec=b.candidate_unit,
                h_vec=b.history_unit,
                user=b.user_unit,
                c_cat=b.candidate_category,
                h_cat=b.history_category,
                h_type=b.history_event_type,
                h_src=b.history_event_source,
                c_pad=~mask,
                h_pad=~b.history_mask,
                c_missing=b.candidate_no_embedding.float(),
                c_num=b.candidate_numeric,
                h_rank=torch.arange(b.history_unit.shape[1])[None, :],
            )
            fields = {k: v.to(device) for k, v in fields.items()}
            logits = net.ranker(fields)
            ix = np.arange(n[group].sum()) + np.repeat(
                o[group] - (n[group].cumsum() - n[group]), n[group]
            )
            raw[ix] = logits[~fields["c_pad"]].float().cpu().numpy()
            x[ix] = captured["x"][~fields["c_pad"]].float().cpu().numpy()
            y[ix] = b.target[mask].numpy().astype("i1")
            if split == "train":
                pos[ix] = b.position[mask].numpy().astype("i2")
    h.remove()
    if not np.isfinite(raw).all() or not np.isfinite(x).all():
        raise ValueError("Incomplete hidden activation export")
    if split == "val":
        oracle = np.load(OUT / "archive-fp32-val.npy")
        if np.abs(raw - oracle).max() > 2e-4:
            raise ValueError(
                f"Raw-order check for hidden features failed {np.abs(raw - oracle).max()}"
            )
    with target.with_suffix(".pending").open("wb") as f:
        np.savez(f, x=x, logit=raw, y=y, pos=pos, n=n)
    target.with_suffix(".pending").replace(target)
    print(split, n.sum(), len(n), flush=True)


def fit(x, base, y, n, w):
    offsets = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    clicks = np.add.reduceat(y, offsets).clip(1)
    yy = y / clicks[g]
    weight = w / w.sum()

    def objective(d):
        d = d.astype("f4")
        s = base + x @ d
        z = s - np.repeat(np.maximum.reduceat(s, offsets), n)
        e = np.exp(z)
        denom = np.add.reduceat(e, offsets)
        ll = np.log(denom) - np.add.reduceat(z * yy, offsets)
        grad = x.T @ ((e / denom[g] - yy) * weight[g]).astype("f4")
        return float(weight @ ll + RIDGE * (d @ d) / 2), (grad + RIDGE * d).astype("f8")

    sol = minimize(
        objective,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 65, "ftol": 1e-10, "gtol": 3e-5, "maxls": 35},
    )
    if not sol.success and np.abs(sol.jac).max() > 5e-4:
        raise ValueError(sol.message)
    return sol.x.astype("f4"), dict(
        success=bool(sol.success),
        objective=float(sol.fun),
        iterations=int(sol.nit),
        max_gradient=float(abs(sol.jac).max()),
    )


def main():
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    with np.load(OUT / "sample.npz") as s:
        panel = dict(s)
    missing = [s for s in ("train", "val") if not (OUT / f"mini-{s}.npz").is_file()]
    if missing:
        free, total = torch.cuda.mem_get_info()
        cap = int(1.4 * 1024**3)
        if free < cap + 2 * 1024**3:
            raise RuntimeError(
                "Insufficient memory headroom for frozen-feature inference"
            )
        torch.cuda.set_per_process_memory_fraction(cap / total)
        model = ArchiveRanker().cuda().eval()
        model.load_state_dict(torch.load(SRC, weights_only=True, map_location="cpu"))
        for s in missing:
            features(s, model, panel["fidx"])
        print(
            "frozen feature inference GPU peak",
            torch.cuda.max_memory_reserved(),
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()
    with np.load(OUT / "mini-train.npz") as u:
        train = dict(u)
    with np.load(OUT / "mini-val.npz") as u:
        val = dict(u)
    x = train["x"].astype("f4")
    vx = val["x"].astype("f4")
    n = val["n"]
    archive = np.load(OUT / "archive-fp32-val.npy")
    frame, g, keys = blend.load_split(blend.FLAT, "val", scores.ALIGN["val"])
    labels = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), frame, g, keys
    )
    np.testing.assert_array_equal(labels["target"].to_numpy(), val["y"])
    masks = {
        k: v
        for k, v in blend.wave_masks(frame).items()
        if k in ("all", "early", "late")
    }
    uid, feed = frame["user_id"].to_numpy(), frame["feed_id"].to_numpy()
    rep = dict(
        checkpoint=str(SRC),
        train_feeds=len(train["n"]),
        train_candidates=len(train["y"]),
        ridge=RIDGE,
        weights="Normalized inverse update size in first seeded epoch of each batching policy; actual rosters. Both optimize the same 128-dimensional original click head and same fixed candidate subsets, regularized about epoch 2. Shared encoder and position head are frozen.",
        source_draw="Uniform source slates in common20, known validation/test buyers excluded. Source checkpoint previously trained on these slates.",
        capped_inverse_pos_mass_below_one=int(
            (
                np.add.reduceat(
                    1 / (1 + train["pos"].astype("f4").clip(0)),
                    train["n"].cumsum() - train["n"],
                )
                < 1
            ).sum()
        ),
        official={},
        paired={},
        optim={},
    )
    per = {}
    for arm in ("base", "current", "original"):
        if arm == "base":
            v = archive
        else:
            d, stats = fit(x, train["logit"], train["y"], train["n"], panel[arm])
            rep["optim"][arm] = stats
            v = archive + vx @ d
        rep["official"][arm], rep["scorer"] = scores.official_report(
            labels, v, frame, g, masks
        )
        per[arm] = ndcg_per_feed(v, val["y"], n.cumsum() - n, n)
    for name in ("base", "current"):
        rep["paired"][f"original_minus_{name}"] = {
            k: blend.pair(per["original"][m], per[name][m], uid[m], feed[m])
            for k, m in masks.items()
        }
    rep["wall_seconds"] = round(time.monotonic() - start, 1)
    save("mini.json", rep)
    print(rep, flush=True)


if __name__ == "__main__":
    main()
