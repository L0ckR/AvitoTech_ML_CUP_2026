"""Compare positive-preserving subsampling, corrected softmax and complete candidate slates."""

import argparse
import copy
import gc
import hashlib
import json
import math

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds, read_flat
from avito_ranker.data.loader import plan_batches
from avito_ranker.training.loss import mean_listwise_loss

from ..dec04_neural.archive_model import MODEL_SHA, ArchiveRanker, cap_candidates
from ..dec04_neural.content import RAW
from ..dec04_neural.density import HOST, insert_covis
from ..dec04_neural.train import evaluation_split, score
from ..fdx_pilot import blend
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import compact_train, training_indices, write_array

OUT = HOST / "dec05_e125_sampling"
SEED = 125118
LIMIT = 128
SCHEMES = ("crop", "inverse", "whole")
CHECKPOINT = HOST / "dec04_neural/e125-checkpoints/selected.pt"
CURRENT = HOST / "dec04_native/panel-density160/covis/first-comparison"


def commit_json(path, value):
    p = path.with_suffix(".pending")
    p.write_text(json.dumps(value, indent=2) + "\n")
    p.replace(path)


def roster():
    tab = read_feeds("train")
    n = tab["M"].to_numpy()
    user = tab["user_id"].to_numpy()
    known = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    known = known[known > 0]
    common = training_indices(len(tab), 630242, 20261202)[:630241]
    ids = np.load(HOST / "dec04_native/panel-density160.npz")
    panel = ids["roster"][ids["adapted"]]
    assert np.isin(panel, common).all() and len(np.unique(panel)) == 160000
    allowed = panel[~np.isin(user[panel], known)]
    rng = np.random.default_rng(SEED)
    bins = ((1, 64, 8192), (65, 128, 4096), (129, 216, 6144), (217, 300, 6144))
    source = np.sort(
        np.concatenate(
            [
                rng.choice(
                    allowed[(n[allowed] >= a) & (n[allowed] <= b)], c, replace=False
                )
                for a, b, c in bins
            ]
        )
    )
    ns = n[source].astype("i8")
    assert not np.isin(user[source], known).any()
    # Compact source rows are stable across arms and the update order is generated once on full slate lengths.
    plan = plan_batches(
        ns,
        np.arange(len(source)),
        4096,
        64,
        shuffle=True,
        rng=np.random.default_rng(SEED),
    )
    assert np.array_equal(np.sort(np.concatenate(plan)), np.arange(24576))
    sig = hashlib.sha256()
    for batch in plan:
        sig.update(np.r_[len(batch), source[batch]].astype("<i8").tobytes())
    den = np.load(HOST / "dec04_shift/density.npz")
    ix = np.searchsorted(den["ids"], source)
    assert np.array_equal(den["ids"][ix], source)
    prob = den["prandom"][ix]
    assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
    assert (
        json.loads(CHECKPOINT.with_name("source-metrics.json").read_text())["selected"]
        == "ep2"
    )
    data = {
        "feeds": len(source),
        "rows": int(ns.sum()),
        "source_fidx_sha256": hashlib.sha256(
            source.astype("<i8").tobytes()
        ).hexdigest(),
        "short_or_equal": int((ns <= LIMIT).sum()),
        "long": int((ns > LIMIT).sum()),
        "length_bands": bins,
        "updates": len(plan),
        "batch_bounds": [4096, 64],
        "plan_sha256": sig.hexdigest(),
        "epochs": 1,
        "seed": SEED,
        "warmstart_ep2_sha256": blend.sha256(CHECKPOINT),
        "archive_model_sha256": MODEL_SHA,
        "adapter": "shared zero-output initialization over bounded 20% co-visit features",
        "additional_train_eval_known_buyer_overlap": 0,
        "existing_ep2_common20_feeds_with_eval_known_buyer": int(
            np.isin(user[common], known).sum()
        ),
        "click_offset": "-0.55*(1-p_random)*log1p(position/8)",
        "aux": "0.30 * CE with target proportional to 1/(1+position), exact same retained slots in all arms",
        "peak_lr": 0.0001,
        "adapter_lr_multiplier": 8.0,
        "weight_decay": 0.0001,
        "dropout": 0.1,
    }
    return tab, source, prob, plan, data


def warm(device):
    torch.manual_seed(SEED)
    m = ArchiveRanker().to(device)
    m.load_state_dict(torch.load(CHECKPOINT, map_location=device, weights_only=True))
    # Match density.attach_adapter, including its initial zero contribution, on either device.
    m.adapter = torch.nn.Sequential(
        torch.nn.Linear(17, 48), torch.nn.GELU(), torch.nn.Linear(48, 1)
    ).to(device)
    torch.nn.init.zeros_(m.adapter[-1].weight)
    torch.nn.init.zeros_(m.adapter[-1].bias)
    return m


def sampled(batch, step):
    n = batch.candidate_mask.sum(1)
    k = ((batch.target > 0) & batch.candidate_mask).sum(1)
    # If positives would fill the cap, inverse-inclusion sampling cannot represent any negatives.
    # Retain this whole batch in every arm. This fallback is also safe for all-positive or empty-target slates.
    fallback = bool(((n > LIMIT) & (k >= LIMIT)).any().item())
    b = copy.copy(batch)
    if not fallback:
        torch.manual_seed(SEED + 8083 + step)
        cap_candidates(b, LIMIT)
    kept = b.candidate_mask.sum(1)
    expected = torch.minimum(n, torch.full_like(n, LIMIT)) if not fallback else n
    assert torch.equal(kept, expected) and torch.equal(
        ((b.target > 0) & b.candidate_mask).sum(1), k
    )
    neg = n - k
    q = torch.where(neg > 0, (kept - k).float() / neg.clamp_min(1), 1.0)
    assert (q > 0).all() and (q <= 1).all()
    return b, q, fallback


def corrected(scores, b, q):
    return (
        scores
        + ((b.target <= 0) & b.candidate_mask).to(scores.dtype) * (-q.log())[:, None]
    )


def losses(model, b, scheme, p, step):
    crop, q, fallback = sampled(b, step)
    use = b if scheme == "whole" else crop
    torch.manual_seed(SEED + 2_000_000 + step)
    with torch.autocast(
        use.device.type, dtype=torch.bfloat16, enabled=use.device.type == "cuda"
    ):
        logit, aux = model(use, with_aux=True)
        exam = logit - 0.55 * (1 - p[use.feed_index, None]) * torch.log1p(
            use.position.float().clamp_min(0) / 8
        )
        main = mean_listwise_loss(
            corrected(exam, crop, q) if scheme == "inverse" else exam,
            use.target,
            use.candidate_mask,
        )
        if scheme == "whole":
            slots = crop.candidate_row - b.candidate_row[:, 0, None]
            aux = aux.gather(1, slots)
        weights = (
            1 + crop.position.float().clamp_min(0)
        ).reciprocal() * crop.candidate_mask
        aux_loss = mean_listwise_loss(aux, weights, crop.candidate_mask)
    return main + 0.30 * aux_loss, crop, fallback


def smoke(tab, src, prob, info):
    sizes = tab["M"].to_numpy()[src]
    off = tab["cand_off"].to_numpy()[src]
    ys = read_flat("train", "cand_target")
    # Two positive-bearing real slates; the short one is padded to the long slate's width.
    selected = []
    for mask in ((sizes >= 16) & (sizes <= 64), sizes >= 250):
        selected.append(
            next(
                int(i)
                for i in np.flatnonzero(mask)
                if 0 < ys[off[i] : off[i] + sizes[i]].sum() < LIMIT
            )
        )
    src_ix = src[selected]
    device = torch.device("cpu")
    d = compact_train(tab, src_ix, RAW, device, 256)
    insert_covis("train", src_ix, d)
    idx = np.arange(len(src_ix))
    batch = d.gather(idx, with_positions=True)
    model = warm(device)
    model.eval()
    p = torch.from_numpy(prob[selected])
    with torch.no_grad():
        crop, q, _ = sampled(batch, 0)
        assert 0 < q[1] < 1 and q[0] == 1
        full_scores = model(batch) - 0.55 * (1 - p[:, None]) * torch.log1p(
            batch.position.float().clamp_min(0) / 8
        )
        sel = crop.candidate_row - batch.candidate_row[:, 0, None]
        s = full_scores.gather(1, sel)
        complete = torch.logsumexp(
            full_scores.masked_fill(~batch.candidate_mask, -torch.inf), 1
        )
        weighted = torch.logsumexp(
            corrected(s, crop, q).masked_fill(~crop.candidate_mask, -torch.inf), 1
        )
        mass = s.double().exp() * crop.candidate_mask
        expected = (
            (mass * torch.where(crop.target > 0, 1.0, 1.0 / q[:, None])).sum(1).log()
        )
        torch.testing.assert_close(weighted.double(), expected, atol=2e-6, rtol=0)
        torch.testing.assert_close(weighted[0], complete[0], atol=2e-6, rtol=0)
        constant = torch.logsumexp(
            corrected(torch.zeros_like(s), crop, q).masked_fill(
                ~crop.candidate_mask, -torch.inf
            ),
            1,
        )
        torch.testing.assert_close(
            constant, batch.candidate_mask.sum(1).float().log(), atol=2e-6, rtol=0
        )
        for scheme in SCHEMES:
            assert torch.isfinite(losses(model, batch, scheme, p, 17)[0])
        # For a real long slate verify that the estimated *mass* averages to the full mass at fixed logits.
        pos = (
            full_scores[1][(batch.target[1] > 0) & batch.candidate_mask[1]]
            .double()
            .exp()
            .sum()
            .item()
        )
        neg = (
            full_scores[1][(batch.target[1] <= 0) & batch.candidate_mask[1]]
            .double()
            .exp()
            .numpy()
        )
        ns = int(crop.candidate_mask[1].sum() - (crop.target[1] > 0).sum())
        rng = np.random.default_rng(128)
        draws = np.array(
            [
                pos + rng.choice(neg, size=ns, replace=False).sum() / float(q[1])
                for _ in range(4096)
            ]
        )
        full = pos + neg.sum()
        z = (draws.mean() - full) / (draws.std(ddof=1) / np.sqrt(len(draws)))
        assert abs(z) < 5
        empty = copy.copy(batch)
        empty.target = torch.zeros_like(batch.target)
        empty_c, empty_q, _ = sampled(empty, 1)
        assert (
            mean_listwise_loss(
                corrected(torch.zeros_like(empty_c.target), empty_c, empty_q),
                empty_c.target,
                empty_c.candidate_mask,
            ).item()
            == 0
        )
        many = copy.copy(batch)
        many.target = batch.candidate_mask.float()
        dense, qq, fb = sampled(many, 2)
        assert (
            fb
            and torch.all(qq == 1)
            and torch.equal(dense.candidate_mask, batch.candidate_mask)
        )
    model.train()
    gradients = {}
    for scheme in SCHEMES:
        model.zero_grad(set_to_none=True)
        loss, _, _ = losses(model, batch, scheme, p, 33)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        assert torch.isfinite(norm) and norm.item() > 0
        gradients[scheme] = float(norm)
    return {
        "real_source_fidx": src_ix.tolist(),
        "sizes": sizes[selected].tolist(),
        "positive": batch.target.sum(1).tolist(),
        "q": q.tolist(),
        "full_log_Z": complete.tolist(),
        "sampled_corrected_log_Z": weighted.tolist(),
        "manual_log_Z": expected.tolist(),
        "mc_draws": len(draws),
        "mc_relative_mass_error": float(draws.mean() / full - 1),
        "mc_standard_errors": float(z),
        "no_click_loss_zero": True,
        "all_positive_fallback_verified": True,
        "training_gradient_norms": gradients,
        "protocol": info,
    }


def run_train(tab, src, prob, plan, info):
    dev = torch.device("cuda")
    d = compact_subset(tab, src, RAW, dev, 256, scattered=True)
    insert_covis("train", src, d)
    p = torch.from_numpy(prob).to(dev)
    for name in SCHEMES:
        dest = OUT / name
        dest.mkdir(exist_ok=True)
        if (dest / "checkpoint.pt").exists():
            r = torch.load(
                dest / "checkpoint.pt", map_location="cpu", weights_only=True
            )
            assert r["protocol"] == info
            continue
        model = warm(dev).train()
        h = hashlib.sha256()
        for w in model.state_dict().values():
            h.update(w.detach().cpu().contiguous().numpy().tobytes())
        start_sha = h.hexdigest()
        groups = [
            {
                "params": [
                    v
                    for k, v in model.named_parameters()
                    if not k.startswith("adapter.")
                ],
                "mult": 1.0,
            },
            {"params": model.adapter.parameters(), "mult": 8.0},
        ]
        opt = torch.optim.AdamW(groups, lr=0.0001, weight_decay=0.0001, fused=True)
        digest = hashlib.sha256()
        fallbacks = 0
        for step, ids in enumerate(plan):
            lr = (
                0.0001
                * min(1.0, (step + 1) / 40)
                * (0.12 + 0.88 * (1 + math.cos(math.pi * step / len(plan))) / 2)
            )
            for group in opt.param_groups:
                group["lr"] = lr * group["mult"]
            b = d.gather(ids, with_positions=True)
            loss, crop, fb = losses(model, b, name, p, step)
            fallbacks += fb
            digest.update(
                crop.candidate_row[crop.candidate_mask]
                .cpu()
                .numpy()
                .astype("<i8")
                .tobytes()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % 150 == 0 or step + 1 == len(plan):
                assert torch.isfinite(norm).item()
                print(name, step + 1, "/", len(plan), loss.item(), flush=True)
        tmp = dest / "checkpoint.pending"
        torch.save(
            {
                "protocol": info,
                "state": model.state_dict(),
                "initial_sha256": start_sha,
                "auxiliary_retained_rows_sha256": digest.hexdigest(),
                "fallback_batches": fallbacks,
            },
            tmp,
        )
        tmp.replace(dest / "checkpoint.pt")
        del model, opt
    del d
    gc.collect()
    torch.cuda.empty_cache()
    states = [
        torch.load(OUT / name / "checkpoint.pt", weights_only=True, map_location="cpu")
        for name in SCHEMES
    ]
    assert (
        len({c["initial_sha256"] for c in states})
        == len({c["auxiliary_retained_rows_sha256"] for c in states})
        == 1
    )
    for split in ("val", "test"):
        data = evaluation_split(split, 256)
        insert_covis(split, np.arange(data.n_feeds), data)
        for name, st in zip(SCHEMES, states, strict=True):
            file = OUT / name / f"{split}.npy"
            if file.is_file():
                assert np.load(file, mmap_mode="r").shape == (data.n_candidates,)
                continue
            model = warm(dev)
            model.load_state_dict(st["state"])
            pred = score(model, data)
            assert np.isfinite(pred).all() and len(pred) == data.n_candidates
            write_array(file, pred)
            del model, pred
        del data
        gc.collect()
        torch.cuda.empty_cache()
    return (
        states[0]["initial_sha256"],
        states[0]["auxiliary_retained_rows_sha256"],
        states[0]["fallback_batches"],
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    OUT.mkdir(parents=True, exist_ok=True)
    t, src, p, plan, info = roster()
    if args.smoke:
        result = smoke(t, src, p, info)
        commit_json(OUT / "smoke.json", result)
        print(result, flush=True)
        return
    gate = HOST / "dec04_native/panel-density160/covis/exam-uniform/source.json"
    assert (
        gate.is_file() and json.loads(gate.read_text())["source_train_feeds"] == 160000
    )
    assert (OUT / "smoke.json").is_file() and json.loads(
        (OUT / "smoke.json").read_text()
    )["protocol"]["plan_sha256"] == info["plan_sha256"]
    if (OUT / "complete.json").exists():
        assert json.loads((OUT / "complete.json").read_text())[
            "sha256"
        ] == blend.sha256(OUT / "results.json")
        return
    from .report import evaluate

    matched = run_train(t, src, p, plan, info)
    evaluate(info, matched)


if __name__ == "__main__":
    main()
