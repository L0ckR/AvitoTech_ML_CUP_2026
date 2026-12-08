"""Successive halving of the complete production r02 followed by matched full-budget refits."""

import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import polars as pl
from scipy.stats import qmc
import torch
from torch.nn import functional as F

from ...observation_model.neural_cache import load_data
from ...frozen_readout.measure import ANCHOR, VAL, FEATURES
from ...cross_seed_latents.measure import CACHE
from ..choice_expert.evaluate import (
    FIT_END,
    TUNE_END,
    R02,
    components,
    ranked_metrics,
    official_scorer,
)
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import HERE as ORIGINAL, apply
from neural_model import HistoryRanker, ranking_loss
from neural_data import collate_feeds

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-end-to-end-tuning-study")
KEY = ["feed_id", "item_id"]
CONTROL = dict(head_lr=1e-4, body_ratio=1.0, alpha=0.0)
RUNGS = [(16, 800), (48, 1600), (144, 2507)]
FULL = 472
BATCH = 32
MICRO = 8


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def setup():
    p = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    data = load_data(VAL, FEATURES, p)
    keys, old, new = arrays("val")
    raw, approved, _, models, _ = baselines()
    assert keys.cast(raw.select(KEY).schema).equals(raw.select(KEY))
    ordered = (
        data.keys.with_row_index("src")
        .with_columns(pl.Series("target", data.targets.numpy(), dtype=pl.Int8))
        .sort(KEY)
    )
    labelled = raw.select(*KEY, "target")
    assert ordered.select(*KEY, "target").cast(labelled.schema).equals(labelled)
    teacher = pl.read_parquet(CACHE / "validation.parquet")
    assert data.keys.equals(teacher.select(KEY).cast(data.keys.schema))
    np.testing.assert_array_equal(teacher["target"].to_numpy(), data.targets.numpy())
    ref = json.loads((ORIGINAL / "submission.json").read_text())
    f = raw["feed_id"].to_numpy()
    base = apply(models["choice_release"], old, new, f, ref["calibration"])
    tt = raw["timestamp"].to_numpy()
    arc = pl.read_parquet(R02 / "seed-666/validation_predictions.parquet").sort(KEY)
    held = raw.filter(pl.Series(tt > FIT_END)).select(*KEY, "target")
    assert arc.select(*KEY, "target").cast(held.schema).equals(held)
    archived = np.full(len(f), np.nan, "f4")
    archived[tt > FIT_END] = arc["score"].to_numpy()
    feed_id, tm, u = [
        data.feeds[k].to_numpy() for k in ("feed_id", "timestamp", "user_id")
    ]
    allowed = np.isin(feed_id, np.unique(f[approved]))
    assert allowed.sum() == 7533
    bound = np.quantile(tm[allowed], 2 / 3)
    hold = allowed & (tm > bound)
    train = allowed & (tm <= bound) & ~np.isin(u, np.unique(u[hold & (u > 0)]))
    assert (train.sum(), hold.sum()) == (5023, 2507)
    assert not np.intersect1d(u[allowed & (u > 0)], u[(tm > FIT_END) & (u > 0)]).size
    order = np.argsort(
        pl.Series(feed_id[hold]).hash(seed=50171).to_numpy(), kind="stable"
    )
    return dict(
        p=p,
        data=data,
        raw=raw,
        feed=f,
        it=raw["item_id"].to_numpy(),
        y=raw["target"].to_numpy(),
        tt=tt,
        base=base,
        archived=archived,
        teacher=teacher["raw"].to_numpy(),
        src=ordered["src"].to_numpy(),
        inner_train=np.flatnonzero(train),
        inner_hold=np.flatnonzero(hold)[order],
        final_train=np.flatnonzero(allowed),
        final_hold=np.flatnonzero(tm > FIT_END),
        ref=ref,
    )


def protocol_parameters():
    # Optuna enrolls the exact scrambled Sobol design before any label is evaluated.
    m = qmc.Sobol(d=3, scramble=True, seed=523619).random_base2(3)[:6]
    rows = [dict(CONTROL)]
    for j, (r, d, k) in enumerate(m):
        rows.append(
            dict(
                head_lr=float(2e-5 * 20**r),
                body_ratio=float(0.1 * 17**d),
                alpha=float(0 if j == 0 else k * 0.6),
            )
        )
    return rows


def schedule(d, ids, steps, seed=666):
    rng = np.random.default_rng(seed)
    buckets = np.diff(d.offsets) + np.diff(d.history_offsets)
    needed = steps * BATCH
    pieces = []
    while len(pieces) < needed:
        shuffled = rng.permutation(ids)
        # Keep neighboring size bins while randomizing the batches globally.
        # A pass visits each eligible feed once, including leftovers.
        grouped = []
        for k in range(0, len(shuffled), 256):
            chunk = shuffled[k : k + 256]
            ordered = chunk[np.argsort(buckets[chunk], kind="stable")]
            grouped.extend(
                ordered[j : j + BATCH] for j in range(0, len(ordered), BATCH)
            )
        perm = rng.permutation(len(grouped))
        trace = np.concatenate([grouped[i] for i in perm])
        pieces.extend(trace.tolist())
        if len(pieces) >= needed:
            break
    return np.asarray(pieces[:needed]).reshape(-1, BATCH)


def init_model(state, config):
    model = HistoryRanker(**state["model_params"])
    model.load_state_dict(state["state_dict"], strict=True)
    named = dict(model.named_parameters())
    head = [p for k, p in named.items() if k.startswith("head.")]
    body = [p for k, p in named.items() if not k.startswith("head.")]
    optimizer = torch.optim.AdamW(
        [
            dict(params=head, lr=config["head_lr"]),
            dict(params=body, lr=config["head_lr"] * config["body_ratio"]),
        ],
        weight_decay=0.01,
    )
    assert all(p.requires_grad for p in model.parameters())
    return model, optimizer


def prepare_batch(z, rows, need_teacher):
    d = z["data"]
    b = collate_feeds([d[int(i)] for i in rows])
    if need_teacher:
        ts = [
            torch.from_numpy(z["teacher"][d.offsets[i] : d.offsets[i + 1]].copy())
            for i in rows
        ]
        teacher = torch.nn.utils.rnn.pad_sequence(ts, batch_first=True)
        return b, teacher
    return b, None


def train(z, state, config, path, plan, start, end):
    model, opt = init_model(state, config)
    if start:
        prior = torch.load(path, map_location="cpu", weights_only=True)
        assert prior["step"] == start and prior["config"] == config
        model.load_state_dict(prior["model"])
        opt.load_state_dict(prior["optimizer"])
    model.train()
    began = time.monotonic()
    sums = 0.0
    a = config["alpha"]
    for step in range(start, end):
        opt.zero_grad(set_to_none=True)
        chunk = plan[step]
        for j in range(0, BATCH, MICRO):
            rows = chunk[j : j + MICRO]
            torch.manual_seed(66600000 + step * (BATCH // MICRO) + j // MICRO)
            b, t = prepare_batch(z, rows, a > 0)
            s = model(b)
            mask = b["candidate_padding"]
            hard = ranking_loss(s, b["target"], mask, kind="listnet")
            objective = hard
            if a:
                lt = F.log_softmax(t.masked_fill(mask, -1e9), dim=1)
                ls = F.log_softmax(s.masked_fill(mask, -1e9), dim=1)
                kl = (lt.exp() * (lt - ls)).sum(dim=1).mean()
                objective = (1 - a) * hard + a * kl
            if not torch.isfinite(objective):
                raise ValueError("Invalid objective")
            (objective * (len(rows) / BATCH)).backward()
            sums += float(hard.detach()) * len(rows) / BATCH
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 32 == 31:
            print(
                path.name,
                "step",
                step + 1,
                "of",
                end,
                round(time.monotonic() - began),
                flush=True,
            )
    file = path.with_suffix(".tmp")
    torch.save(
        dict(
            step=end,
            config=config,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
        ),
        file,
    )
    file.replace(path)
    changed = [
        k
        for k, v in model.state_dict().items()
        if not torch.equal(v, state["state_dict"][k])
    ]
    groups = {k.split(".")[0] for k, _ in model.named_parameters()}
    assert groups == {k.split(".")[0] for k in changed}
    ids = z["data"].feeds["feed_id"].to_numpy()[plan[:end].ravel()]
    audit = dict(
        steps=end,
        unique_feeds=len(np.unique(ids)),
        visits=len(ids),
        changed_tensors=len(changed),
        parameter_tensors=len(list(model.parameters())),
        parameters=sum(x.numel() for x in model.parameters()),
        changed_modules=sorted(groups),
        mean_hard_loss=sums / (end - start),
        duration_seconds=time.monotonic() - began,
        ordered_feeds_sha256=hashlib.sha256(
            np.asarray(ids, dtype="<i8").tobytes()
        ).hexdigest(),
    )
    return model, audit


@torch.inference_mode()
def prediction(z, model, ids):
    d = z["data"]
    sizes = np.diff(d.offsets)
    history = np.diff(d.history_offsets)
    pool = ids[np.lexsort((sizes[ids], history[ids] // 32, sizes[ids] // 32))]
    output = np.full(len(d.keys), np.nan, "f4")
    model.eval()
    for left in range(0, len(pool), 16):
        xs = pool[left : left + 16]
        b, _ = prepare_batch(z, xs, False)
        pos = np.concatenate([np.arange(d.offsets[i], d.offsets[i + 1]) for i in xs])
        output[pos] = model(b)[~b["candidate_padding"]].numpy()
    return output[z["src"]]


def standalone(z, p):
    v = np.isfinite(p)
    f, i, y = (z[k][v] for k in ("feed", "it", "y"))
    nd, _ = ranked_metrics(p[v], f, i, y)
    return float(nd.mean())


def rank_overlay(b, new, archive, f, it):
    canonical = np.lexsort((it, archive, f))
    desired = np.lexsort((it, new, f))
    mapped = np.empty_like(archive)
    mapped[desired] = archive[canonical]
    return (b.astype(float) + (mapped - archive) / 3.0).astype("f4")


def official(z, sc):
    out = {}
    judge = official_scorer()
    for wave, take in [
        ("early", (z["tt"] > FIT_END) & (z["tt"] <= TUNE_END)),
        ("late", z["tt"] > TUNE_END),
    ]:
        f, it, y, b, arc = (z[k][take] for k in ("feed", "it", "y", "base", "archived"))
        assert np.array_equal(rank_overlay(b, arc, arc, f, it), b)
        preds = {
            "released": b,
            "archived_seed666": arc,
            "production_seed666": z["teacher"][z["src"]][take],
        }
        for tag, p in sc.items():
            preds[tag] = p[take]
            preds[tag + "_ensemble"] = rank_overlay(b, p[take], arc, f, it)
        vals = {k: ranked_metrics(v, f, it, y) for k, v in preds.items()}
        report = {}
        for k, (nd, top) in vals.items():
            baseline, prev = vals["released"]
            control, ctop = vals["control_ensemble"]
            actual = judge(pl.DataFrame(dict(feed_id=f, target=y, score=preds[k])))[
                "ndcg"
            ]
            np.testing.assert_allclose(actual, nd.mean(), atol=1e-12, rtol=0)
            report[k] = dict(
                ndcg=float(actual),
                to_release=float((nd - baseline).mean()),
                to_matched_ensemble=float((nd - control).mean()),
                first_fixed=int(((y[top] > 0) & (y[prev] == 0)).sum()),
                first_lost=int(((y[top] == 0) & (y[prev] > 0)).sum()),
            )
        out[wave] = report
    return out


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    WORK.mkdir(exist_ok=True)
    z = setup()
    p = z["p"]
    design = protocol_parameters()
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.RandomSampler(seed=523619)
    )
    for conf in design:
        study.enqueue_trial(conf)
    trials = []
    for i in range(len(design)):
        trial = study.ask()
        settings = dict(
            head_lr=trial.suggest_float("head_lr", 2e-5, 4e-4, log=True),
            body_ratio=trial.suggest_float("body_ratio", 0.1, 1.7, log=True),
            alpha=trial.suggest_float("alpha", 0.0, 0.6),
        )
        assert settings == design[i]
        trials.append(trial)
    cfg = {
        "optuna_version": optuna.__version__,
        "cpu_threads": torch.get_num_threads(),
        "production_checkpoint": str(ANCHOR),
        "hash_production": hashlib.sha256(ANCHOR.read_bytes()).hexdigest(),
        "seed": 666,
        "parameters": design,
        "rungs": [],
    }
    sched = schedule(z["data"], z["inner_train"], RUNGS[-1][0])
    active = list(range(7))
    prev = 0
    for step, size in RUNGS:
        records = {}
        for num in active:
            path = WORK / f"inner-{num}.pt"
            began = time.monotonic()
            saved = WORK / f"inner-{num}-{step}.json"
            if saved.exists() and path.exists():
                records[num] = json.loads(saved.read_text())
                assert records[num]["config"] == design[num]
            else:
                model, audit = train(z, p, design[num], path, sched, prev, step)
                score = standalone(z, prediction(z, model, z["inner_hold"][:size]))
                records[num] = dict(
                    ndcg=score,
                    audit=audit,
                    config=design[num],
                    seconds=time.monotonic() - began,
                )
                write(saved, records[num])
            trials[num].report(records[num]["ndcg"], step)
            print("rung", step, "trial", num, records[num]["ndcg"], flush=True)
            write(
                WORK / "progress.json",
                dict(step=step, trial=num, stage="inner", measured=records),
            )
        ranking = sorted(
            [n for n in active if n != 0], key=lambda n: (-records[n]["ndcg"], n)
        )
        cfg["rungs"].append(dict(step=step, eval_feeds=size, records=records))
        write(HERE / "search.json", cfg)
        if step < 144:
            survivors = [0] + ranking[: (3 if step == 16 else 1)]
            for n in active:
                if n not in survivors:
                    study.tell(trials[n], state=optuna.trial.TrialState.PRUNED)
            active = survivors
        else:
            for n in active:
                study.tell(trials[n], records[n]["ndcg"])
        prev = step
    alt = active[1]
    chosen = max(active, key=lambda n: records[n]["ndcg"])
    cfg.update(finalist=alt, selected=chosen)
    write(HERE / "search.json", cfg)
    plan = schedule(z["data"], z["final_train"], FULL)
    assert len(np.unique(plan)) == 7533
    pred = {}
    audits = {}
    for name, num in [("control", 0), ("challenger", alt)]:
        path = WORK / f"final-{num}.pt"
        saved = WORK / f"final-{num}-472.json"
        outfile = WORK / f"pred-{num}.npy"
        if saved.exists() and outfile.exists():
            audits[name] = json.loads(saved.read_text())
            pred[name] = np.load(outfile)
        else:
            model, audits[name] = train(z, p, design[num], path, plan, 0, FULL)
            pred[name] = prediction(z, model, z["final_hold"])
            np.save(outfile, pred[name])
            write(saved, audits[name])
        assert np.array_equal(np.isfinite(pred[name]), z["tt"] > FIT_END)
        print("final scored", name, flush=True)
    assert (
        audits["control"]["ordered_feeds_sha256"]
        == audits["challenger"]["ordered_feeds_sha256"]
    )
    cfg.update(final_audits=audits, waves=official(z, pred))
    write(HERE / "results.json", cfg)
    print(cfg["waves"], flush=True)


if __name__ == "__main__":
    main()
