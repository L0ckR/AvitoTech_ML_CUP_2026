"""Paired randomized adaptations of all original weights and the candidate-specific prefix interaction."""

import json
import time
import hashlib
import numpy as np
import polars as pl
from .states import HERE, WORK, SOURCE, SUP, ARMS, torch, write, digest
from .model import ContextRanker
from neural_model import HistoryRanker, ranking_loss
from ...order_selected_r02.data import canonical
from ...r02_tuning.run import schedule, FULL, setup, prepare_batch, FIT_END

SEEDS = (42, 666)


def inputs():
    z = setup()
    d = z["data"]
    ff = d.feeds["feed_id"].to_numpy()
    owners = np.load(SUP / "val/feed.npy")
    native = np.searchsorted(owners, ff)
    np.testing.assert_array_equal(ff, owners[native])
    src = z["src"]
    cand = np.load(SOURCE / "val-candidate.npy")
    items = np.load(SUP / "val/item.npy")
    np.testing.assert_array_equal(
        np.repeat(owners, np.load(SUP / "val/size.npy")), z["feed"]
    )
    np.testing.assert_array_equal(items, z["it"])
    np.testing.assert_array_equal(np.load(SUP / "val/target.npy"), z["y"])
    local = np.empty(len(src), "i4")
    local[src] = cand
    z["index"] = local
    z["buyer"] = {}
    z["targets"] = {}
    for arm in ARMS[1:]:
        z["buyer"][arm] = torch.from_numpy(
            np.load(WORK / f"states-{arm}.npy")[native]
        ).cuda()
        z["targets"][arm] = torch.from_numpy(np.load(WORK / f"items-{arm}.npy")).cuda()
    null = torch.zeros_like(z["buyer"]["ordered"])
    z["buyer"]["zero"] = null
    z["targets"]["zero"] = z["targets"]["ordered"]
    assert len(z["final_hold"]) == 6880 and len(z["final_train"]) == 7533
    return z


def batch(z, ids, arm):
    d = z["data"]
    b, _ = prepare_batch(z, ids, False)
    out = {key: values.cuda() for key, values in b.items() if key != "position"}
    lengths = np.diff(d.offsets)[ids]
    cols = np.arange(int(lengths.max()))
    valid = cols[None, :] < lengths[:, None]
    ix = np.where(valid, d.offsets[ids, None] + cols, 0)
    keys = z["index"][ix]
    keys[~valid] = 0
    keys = torch.as_tensor(keys, device="cuda").long()
    q = z["buyer"][arm][torch.as_tensor(ids, device="cuda")]
    v = z["targets"][arm][keys].float()
    out.update(
        buyer_context=q,
        item_target=v,
        target_available=(keys != 0) & q.abs().any(1)[:, None],
    )
    return out


@torch.inference_mode()
def score(z, m, ids, arm):
    d = z["data"]
    m.eval()
    size = np.diff(d.offsets)
    hist = np.diff(d.history_offsets)
    order = ids[np.lexsort((size[ids], hist[ids] // 32, size[ids] // 32))]
    outs = np.full(len(d.keys), np.nan, "f4")
    for start in range(0, len(order), 32):
        ix = order[start : start + 32]
        b = batch(z, ix, arm)
        vals = m(b)[~b["candidate_padding"]].float().cpu().numpy()
        rr = np.concatenate([np.arange(d.offsets[k], d.offsets[k + 1]) for k in ix])
        outs[rr] = vals
    return outs[z["src"]]


def parity(z, state, seed):
    m = HistoryRanker(**state["model_params"]).cuda()
    m.load_state_dict(state["state_dict"])
    new = ContextRanker(state).cuda()
    h = z["final_hold"]
    size = np.diff(z["data"].offsets)
    selected = h[np.argsort(size[h], kind="stable")][
        np.linspace(0, len(h) - 1, 32, dtype=int)
    ]
    native = score(z, m, selected, "zero")
    ok = np.isfinite(native)
    for arm in ARMS:
        np.testing.assert_array_equal(native[ok], score(z, new, selected, arm)[ok])
    return dict(
        rows=int(ok.sum()),
        feeds=len(selected),
        min_length=int(size[selected].min()),
        max_length=int(size[selected].max()),
        bitwise=True,
        seed=seed,
    )


def train(z, p, seed, arm, plan):
    m = ContextRanker(p).cuda().train()
    old = [v for k, v in m.named_parameters() if k in p["state_dict"]]
    extra = [*m.buyer_scale.parameters(), *m.item_interaction.parameters()]
    opt = torch.optim.AdamW(
        [dict(params=old, lr=0.0001), dict(params=extra, lr=0.0005)], weight_decay=0.01
    )
    start = time.monotonic()
    for step, ids in enumerate(plan):
        opt.zero_grad(set_to_none=True)
        for off in range(0, len(ids), 16):
            torch.manual_seed(seed * 10_000_000 + step * 4 + off // 16)
            b = batch(z, ids[off : off + 16], arm)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = m(b)
                loss = ranking_loss(
                    v, b["target"], b["candidate_padding"], kind="listnet"
                )
            (loss * (len(v) / len(ids))).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 200 == 0:
            print(seed, arm, step + 1, round(time.monotonic() - start), flush=True)
    w = {k: v.detach().cpu() for k, v in m.state_dict().items()}
    changed = sum(not torch.equal(w[k], v) for k, v in p["state_dict"].items())
    assert changed == 46
    norms = [float(a.norm().detach().item()) for a in extra]
    assert (sum(norms) == 0) == (arm == "zero")
    tmp = WORK / f"{arm}-{seed}.partial"
    torch.save(w, tmp)
    tmp.replace(WORK / f"{arm}-{seed}.pt")
    return m, dict(
        steps=len(plan),
        visits=plan.size,
        distinct_feeds=len(np.unique(plan)),
        plan_sha256=hashlib.sha256(plan.astype("<i4").tobytes()).hexdigest(),
        native_tensors_changed=changed,
        extra_weights=sum(v.numel() for v in extra),
        extra_norms=norms,
        seconds=time.monotonic() - start,
        gpu_peak_reserved=torch.cuda.max_memory_reserved(),
    )


def main():
    canonical.set_libraries("cuda")
    assert torch.cuda.is_available()
    z = inputs()
    held = z["tt"] > FIT_END
    z["raw"].filter(pl.Series(held)).select(
        "feed_id", "item_id", "target"
    ).write_parquet(WORK / "keys.parquet")
    results = []
    for seed in SEEDS:
        ck = canonical.TEACHER / f"seed-{seed}/pretrained.pt"
        state = torch.load(ck, map_location="cpu", weights_only=True)
        z["data"].set_normalization(state["normalization"])
        write(HERE / f"parity-{seed}.json", parity(z, state, seed))
        plan = schedule(z["data"], z["final_train"], FULL, seed=seed)
        assert plan.shape == (472, 32)
        for arm in ARMS:
            receipt = HERE / f"{arm}-{seed}.json"
            dest = WORK / f"{arm}-{seed}.npy"
            if receipt.exists() and dest.exists():
                results.append(json.loads(receipt.read_text()))
                continue
            m, audit = train(z, state, seed, arm, plan)
            result = score(z, m, z["final_hold"], arm)
            assert np.array_equal(np.isfinite(result), held)
            np.save(dest, result[held])
            if arm == "ordered":
                np.save(
                    WORK / f"input-off-{seed}.npy",
                    score(z, m, z["final_hold"], "zero")[held],
                )
            if arm == "zero":
                control = np.load(f"/tmp/avito-graph-tokens-full/pred-{seed}-zero.npy")[
                    held
                ]
                diff = np.abs(control - result[held])
                audit["prior_zero_mean_abs"] = float(diff.mean())
                audit["prior_zero_max_abs"] = float(diff.max())
            audit.update(
                arm=arm,
                seed=seed,
                starting_sha256=digest(ck),
                scores_sha256=digest(dest),
            )
            write(receipt, audit)
            results.append(audit)
            print("complete", arm, seed, audit, flush=True)
            del m
    write(HERE / "training.json", results)
    from .evaluate import main as evaluate

    evaluate()


if __name__ == "__main__":
    main()
