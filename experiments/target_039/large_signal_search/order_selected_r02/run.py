"""Adapt the two deployed checkpoints with one pass on every registered matched arm."""

import argparse
import json
import numpy as np
import polars as pl
from .data import ARMS, HERE, WORK, ROSTER, canonical, torch, prepare, write, digest
from ..choice_expert.evaluate import R02
from experiments.neural_fulltrain_20261117.compare import ordinal

SEEDS = (42, 666)


def val_source(p):
    d, h = canonical.prepare_validation(p)
    d.set_normalization(p["normalization"])
    ix = np.concatenate([np.arange(d.offsets[i], d.offsets[i + 1]) for i in h])
    raw = (
        d.keys[ix]
        .with_columns(
            pl.Series("target", d.targets.numpy()[ix].astype("i1")),
            pl.Series("idx", ix),
        )
        .sort("feed_id", "item_id")
    )
    assert len(raw) == 662210 and raw["feed_id"].n_unique() == 6880
    return d, h, raw


@torch.inference_mode()
def scores(m, d, h, raw):
    m.eval()
    sz = np.diff(d.offsets)
    hi = np.diff(d.history_offsets)
    rr = h[np.lexsort((sz[h], hi[h] // 32, sz[h] // 32))]
    out = np.full(len(d.keys), np.nan, "f4")
    for j in range(0, len(rr), 32):
        ix = rr[j : j + 32]
        b = canonical.device_batch([d[int(k)] for k in ix], "cuda")
        v = m(b)[~b["candidate_padding"]].float().cpu().numpy()
        q = np.concatenate([np.arange(d.offsets[i], d.offsets[i + 1]) for i in ix])
        out[q] = v
    arr = out[raw["idx"].to_numpy()]
    assert np.isfinite(arr).all()
    return arr


def start():
    WORK.mkdir(parents=True, exist_ok=True)
    p = canonical.load_state(42)
    d, h, raw = val_source(p)
    k = raw.drop("idx")
    k.write_parquet(WORK / "keys.parquet")
    report = {}
    for s in SEEDS:
        p = canonical.load_state(s)
        d.set_normalization(p["normalization"])
        m = canonical.model_from(p, "cuda")
        z = scores(m, d, h, raw)
        np.save(WORK / f"start-{s}.npy", z)
        ref = pl.read_parquet(R02 / f"seed-{s}/validation_predictions.parquet").sort(
            "feed_id", "item_id"
        )
        assert ref.select(k.columns).cast(k.schema).equals(k)
        f, i, y = [k[c].to_numpy() for c in ("feed_id", "item_id", "target")]
        old = ref["score"].to_numpy()
        q = ordinal(f, i, z)
        qo = ordinal(f, i, old)
        e = np.abs(z - old)
        report[s] = dict(
            checkpoint_sha256=digest(canonical.TEACHER / f"seed-{s}/model.pt"),
            mean_absolute=float(e.mean()),
            max_absolute=float(e.max()),
            changed_candidate_ranks=int((q != qo).sum()),
            changed_positive_ranks=int(((q != qo) & (y > 0)).sum()),
        )
    report["keys_sha256"] = digest(WORK / "keys.parquet")
    write(HERE / "start.json", report)
    print(report, flush=True)


def train():
    canonical.set_libraries("cuda")
    if not (HERE / "start.json").exists():
        start()
    p = canonical.load_state(42)
    d, h, raw = val_source(p)
    assert raw.drop("idx").equals(pl.read_parquet(WORK / "keys.parquet"))
    shards, loc, table = prepare(p)
    n = len(table[ARMS[0]])
    roster_hash = digest(ROSTER)
    lens = np.maximum.reduce([x["size"].to_numpy() for x in table.values()])
    receipt = []
    for seed in SEEDS:
        state = canonical.load_state(seed)
        d.set_normalization(state["normalization"])
        for sh in shards:
            sh.set_normalization(state["normalization"])
        rg = np.random.default_rng(seed + 417690)
        perm = rg.permutation(n)
        ordered = perm[np.argsort(lens[perm] // 16, kind="stable")]
        groups = [ordered[j : j + 64] for j in range(0, n, 64)]
        plan = [groups[j] for j in rg.permutation(len(groups))]
        assert np.array_equal(np.sort(np.concatenate(plan)), np.arange(n))
        for arm in ARMS:
            sc = WORK / f"{arm}-{seed}.npy"
            card = HERE / f"{arm}-{seed}.json"
            pt = WORK / f"{arm}-{seed}.pt"
            if sc.exists() and card.exists() and pt.exists():
                record = json.loads(card.read_text())
                assert record["roster_sha256"] == roster_hash
                receipt.append(record)
                continue
            model = canonical.model_from(state, "cuda")
            audit = canonical.fit(
                model, shards, loc[arm], plan, "cuda", seed, 8, expected_feeds=n
            )
            w = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            changed = sum(
                not torch.equal(w[k], v) for k, v in state["state_dict"].items()
            )
            assert changed == 46
            torch.save(w, pt.with_suffix(".partial"))
            pt.with_suffix(".partial").replace(pt)
            np.save(sc, scores(model, d, h, raw))
            audit.update(
                seed=seed,
                arm=arm,
                native_tensors_changed=changed,
                parameters=sum(p.numel() for p in model.parameters()),
                roster_sha256=roster_hash,
                checkpoint_sha256=digest(canonical.TEACHER / f"seed-{seed}/model.pt"),
                trained_sha256=digest(pt),
                prediction_sha256=digest(sc),
            )
            write(card, audit)
            receipt.append(audit)
            print("complete", arm, seed, audit, flush=True)
    for seed in SEEDS:
        assert len({x["plan_sha256"] for x in receipt if x["seed"] == seed}) == 1
    write(HERE / "training.json", receipt)
    from .evaluate import evaluate

    evaluate()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["start", "fit"])
    args = p.parse_args()
    if args.mode == "start":
        canonical.set_libraries("cuda")
        start()
    else:
        train()
