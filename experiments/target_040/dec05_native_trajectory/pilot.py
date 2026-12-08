"""One matched source epoch from a rich FDX checkpoint, with frozen SASRec inputs."""

import gc
import json
import time
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds, rows_of_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.paths import recipe_dir
from avito_ranker.training.predict import predict
from avito_ranker.training.train import TrainingRecipe
from ..dec04_native.train import (
    CAP,
    MAX_FEEDS,
    SIZE_EDGES,
    POS_EDGES,
    DIST_EDGES,
    nuisance,
    source_loss,
)
from ..dec04_native.panel import FLAT
from ..fdx_pilot.train import write_array
from .inputs import (
    ARMS,
    ARM_SIZE,
    CACHE,
    ENCODER,
    OUT,
    PARENT,
    SEED,
    array_sha,
    attach,
    covis_inputs,
    expand,
    from_low,
    load_encoder,
    permute,
    raw_sequence,
    read_parent,
    sha,
    source_panel,
    train_data,
)


def save_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def arms(real, n, cat, feed):
    shuffled, moved = permute(real, n, cat, feed)
    if moved == 0 or np.array_equal(real, shuffled):
        raise ValueError(
            "Within-slate category permutation unexpectedly preserves every row"
        )
    return dict(control=np.zeros_like(real), shuffled=shuffled, trajectory=real), moved


def category_rows(split, meta, idx=None):
    cat = np.load(FLAT / split / "cand_category_id.npy", mmap_mode="r")
    if idx is None:
        return cat
    return cat[
        rows_of_feeds(meta["cand_off"].to_numpy()[idx], meta["M"].to_numpy()[idx])
    ]


def verify_export(seq, data, raw):
    """Repeat complete original scoring batches to compare the exported tensor to this checkpoint."""
    batches = data.plan_batches(np.arange(data.n_feeds), CAP, MAX_FEEDS)
    selected = np.unique(np.linspace(0, len(batches) - 1, 7, dtype=int))
    checked = 0
    peak = np.zeros(raw.shape[1])
    with (
        torch.inference_mode(),
        torch.autocast(
            data.device.type, dtype=torch.bfloat16, enabled=data.device.type == "cuda"
        ),
    ):
        for j in selected:
            b = data.gather(batches[j])
            _, low, _ = seq.affinities(b, export=True)
            rows = b.candidate_row[b.candidate_mask].cpu().numpy()
            values = low[b.candidate_mask].float().cpu().numpy()
            peak = np.maximum(peak, np.abs(values - raw[rows]).max(0))
            checked += len(rows)
    # Different kernel choices can differ by one BF16 quantization bin on cosine or dot products.
    tolerance = np.array(
        [0.15, 0.15, 0.15, 0.012, 0.012, 0, 0.012, 0.15, 0.012, 0.012, 0.012, 0]
    )
    if not np.all(peak <= tolerance):
        raise ValueError(
            f"Frozen sequence export disagrees with epoch 3 on {data.name}: {peak}"
        )
    return dict(
        candidates=checked,
        batches=len(selected),
        max_abs_error_by_low_column=peak.tolist(),
    )


def train_all(seq, meta, ids, prob, device, parent, cfg, storage, record):
    path = OUT / "train.json"
    if path.is_file() and all((OUT / f"{tag}.pt").is_file() for tag in ARMS):
        old = json.loads(path.read_text())
        if old["protocol"] != record:
            raise ValueError("Incompatible completed pilot")
        return
    data = train_data(meta, ids, device, storage, parent)
    n = data.feed_sizes.astype("i8")
    begin = time.monotonic()
    real = from_low(raw_sequence(seq, data), n)
    blocks, moved = arms(
        real, n, category_rows("train", meta, ids), meta["feed_id"].to_numpy()[ids]
    )
    stage = dict(
        protocol=record,
        candidates=int(n.sum()),
        shuffled_nonfixed_rows=moved,
        encode_seconds=round(time.monotonic() - begin, 3),
        arms={},
    )
    idx = np.arange(len(ids))
    table, fold = nuisance(meta, {"roster": ids, "prob": prob}, idx)
    offset = torch.from_numpy(table).to(device)
    fold = torch.from_numpy(fold.astype("i8")).to(device)
    pp = torch.from_numpy(prob.astype("f4")).to(device)
    edges = [
        torch.tensor(x, device=device) for x in (SIZE_EDGES, POS_EDGES, DIST_EDGES)
    ]
    recipe = TrainingRecipe.read(recipe_dir() / "student_wide.toml")
    data.set_domain_mix(prob)
    original = data.inputs
    batches = data.plan_batches(idx, CAP, MAX_FEEDS, True, np.random.default_rng(SEED))
    np.testing.assert_array_equal(np.sort(np.concatenate(batches)), idx)
    for tag in ARMS:
        checkpoint = OUT / f"{tag}.pt"
        if checkpoint.is_file():
            old = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if old["protocol"] != record or old["tag"] != tag:
                raise ValueError("Foreign pilot arm")
            stage["arms"][tag] = old["training"]
            del old
            continue
        model, extended = expand(parent, cfg)
        model = model.to(device).train()
        attach(data, original, extended.view, blocks[tag])
        ingress = {"dense_mlp.0.weight", "wide.weight"}
        groups = [
            dict(
                params=[v for k, v in model.named_parameters() if k not in ingress],
                lr=record["lr"],
            ),
            dict(
                params=[v for k, v in model.named_parameters() if k in ingress],
                lr=record["ingress_lr"],
            ),
        ]
        opt = torch.optim.AdamW(groups, weight_decay=0.01)
        torch.manual_seed(SEED)
        begin = time.monotonic()
        for step, group in enumerate(batches, 1):
            b = data.gather(group, with_positions=True)
            loss = source_loss(model, b, pp, recipe, offset, fold, edges)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 100 == 0 or step == len(batches) or step == 1:
                if not torch.isfinite(norm).item():
                    raise ValueError(f"Nonfinite gradient {tag}, step {step}")
                print(tag, step, len(batches), float(loss.detach()), flush=True)
        training = dict(steps=step, seconds=round(time.monotonic() - begin, 3))
        pending = checkpoint.with_suffix(".pending")
        torch.save(
            dict(
                model=model.state_dict(),
                config=extended.to_dict(),
                tag=tag,
                protocol=record,
                training=training,
            ),
            pending,
        )
        pending.replace(checkpoint)
        stage["arms"][tag] = training
        del model, opt, loss, b, norm
    save_json(path, stage)


def predict_all(seq, split, parent, cfg, storage, record, device):
    receipt = OUT / f"{split}-predictions.json"
    if receipt.is_file() and all(
        (OUT / f"{arm}-{split}.npy").is_file() for arm in ARMS
    ):
        if json.loads(receipt.read_text())["protocol"] != record:
            raise ValueError("Stale predictions")
        return
    ev = load_split(split, storage, device, parent["record"]["history"])
    covis_inputs.attach(split, ev, storage)
    if ev.view != cfg.view:
        raise ValueError("Incorrect bounded evaluation view")
    raw = np.load(CACHE / f"{split}-low.npy", mmap_mode="r")
    verified = verify_export(seq, ev, raw)
    n = ev.feed_sizes.astype("i8")
    meta = read_feeds(split)
    blocks, moved = arms(
        from_low(raw, n), n, category_rows(split, meta), meta["feed_id"].to_numpy()
    )
    original = ev.inputs
    for tag in ARMS:
        ck = torch.load(OUT / f"{tag}.pt", map_location="cpu", weights_only=True)
        if ck["protocol"] != record or ck["tag"] != tag:
            raise ValueError("Stale model")
        model, extended = expand(parent, cfg)
        model.load_state_dict(ck["model"])
        attach(ev, original, extended.view, blocks[tag])
        pred = predict(
            model.to(device), ev, max_candidates=CAP, max_feeds=MAX_FEEDS, tf32=True
        )
        if pred.shape != (n.sum(),) or not np.isfinite(pred).all():
            raise ValueError("Incomplete prediction")
        write_array(OUT / f"{tag}-{split}.npy", pred)
        del model, ck
    save_json(
        receipt,
        dict(
            protocol=record,
            verified=verified,
            shuffled_nonfixed_rows=moved,
            rows=int(n.sum()),
        ),
    )
    print(split, verified, flush=True)


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    seq, proof = load_encoder(device)
    meta = read_feeds("train")
    ids, prob, panel = source_panel(meta)
    parent, cfg, storage = read_parent()
    if parent["record"]["selected_fidx_sha256"] != panel["parent_fidx_sha256"]:
        raise ValueError("Base-weight training fidx differs from receipt")
    record = dict(
        parent=str(PARENT),
        parent_sha256=sha(PARENT),
        encoder=str(ENCODER),
        encoder_sha256=sha(ENCODER),
        sequence_train_sha256=proof["roster_sha256"],
        panel=panel,
        features=[c.file for c in expand(parent, cfg)[1].view.columns[-6:]],
        lr=3e-5,
        ingress_lr=1e-4,
        seed=SEED,
        epochs=1,
        batch_candidates=CAP,
        batch_feeds=MAX_FEEDS,
        policy="All arms expand FDX with zero initial weights and receive identical position-corrected batches, dropout seed and AdamW updates.",
    )
    if len(ids) != ARM_SIZE or array_sha(ids) != panel["fidx_sha256"]:
        raise ValueError("Unexpected pilot panel")
    with (OUT / "panel.pending").open("wb") as f:
        np.savez(f, fidx=ids, random_probability=prob)
    (OUT / "panel.pending").replace(OUT / "panel.npz")
    train_all(seq, meta, ids, prob, device, parent, cfg, storage, record)
    gc.collect()
    torch.cuda.empty_cache()
    for split in ("val", "test"):
        predict_all(seq, split, parent, cfg, storage, record, device)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
