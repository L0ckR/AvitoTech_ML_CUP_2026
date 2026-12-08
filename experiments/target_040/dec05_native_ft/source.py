"""Choose the student parent by matching the three registered snapshots on the same early buyers."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Ranker

from ..dec05_e125_packed.panel import digest, json_out
from ..fdx_pilot import blend


def choose(folder, out, config, data, dev, eligible, folds, score):
    avg = folder.parent / "average-early"
    assert json.loads((avg / "selection.json").read_text())["selected"] == "1+2"
    cases = {
        "final_early": (folder / "early.pt", folder / "early-val.npy"),
        "final_swa": (folder / "swa.pt", folder / "swa-val.npy"),
        "mean_epoch_1_2": (avg / "selected.pt", avg / "early-val.npy"),
    }
    hashes = {
        name: {"weights": blend.sha256(w), "val": blend.sha256(v)}
        for name, (w, v) in cases.items()
    }
    rowmask = np.repeat(eligible, data.feed_sizes)
    ids = np.flatnonzero(eligible)
    n = data.feed_sizes[ids]
    assert len(ids) == 2052
    receipt = out / "source-selection.json"

    def weights(name):
        p = torch.load(cases[name][0], map_location="cpu", weights_only=True, mmap=True)
        if name == "mean_epoch_1_2":
            return p
        assert p["config"] == config.to_dict()
        return p["model"]

    def ndcg(arr):
        return ndcg_per_feed(arr[rowmask], data.targets[rowmask], n.cumsum() - n, n)

    if receipt.is_file():
        record = json.loads(receipt.read_text())
        assert record["hashes"] == hashes and record["early_fidx_sha256"] == digest(
            ids.astype("<i8")
        )
    else:
        parents = [folder / f"epoch-{i}.pt" for i in (1, 2)]
        left, right = [
            torch.load(f, map_location="cpu", weights_only=True, mmap=True)
            for f in parents
        ]
        mean = weights("mean_epoch_1_2")
        for key, value in mean.items():
            expected = (
                torch.stack((left[key], right[key])).mean(0)
                if value.is_floating_point()
                else left[key]
            )
            assert torch.equal(value, expected), f"Inconsistent mean for {key}"
        del left, right, mean
        network = Ranker(config).to(dev)
        matched_feeds = {}
        archived = {}
        for name, (_, v) in cases.items():
            network.load_state_dict(weights(name))
            matched_feeds[name] = ndcg(score(network, data, ids))
            archived[name] = float(ndcg(np.load(v, mmap_mode="r")).mean())
        matched = {k: float(v.mean()) for k, v in matched_feeds.items()}
        best = max(cases, key=matched.get)
        record = {
            "chosen": best,
            "device": str(dev),
            "feeds": len(ids),
            "early_fidx_sha256": digest(ids.astype("<i8")),
            "rule": "highest NDCG among final early, final SWA, fixed mean(epoch 1,2), all re-scored on identical early buyer-disjoint feeds, hardware and inference batches",
            "hashes": hashes,
            "mean_source_sha256": [blend.sha256(f) for f in parents],
            "ranker_config_sha256": hashlib.sha256(
                json.dumps(config.to_dict(), sort_keys=True).encode()
            ).hexdigest(),
            "matched_early": matched,
            "leave_validation_fold_out_choices": [
                max(cases, key=lambda k: matched_feeds[k][~np.isin(ids, held)].mean())
                for _, held in folds
            ],
            "archived_early": archived,
            "file": str(cases[best][0]),
        }
        json_out(receipt, record)
        json_out(Path(__file__).with_name("student-source-selection.json"), record)
        print("frozen parent", record, flush=True)
    name = record["chosen"]
    return cases[name][0], cases[name][1], weights(name), record


def verify_staging(c, score, logical_feeds):
    from avito_ranker.model.blocks import tf32_matmul
    from avito_ranker.training.loss import listwise_loss

    from ..dec05_teacher_gate.student import memory_batch

    data = c["val"]
    fit = c["ids"]
    lengths = data.feed_sizes[fit]
    chosen = np.r_[fit[np.argsort(lengths)[:2]], fit[np.argsort(lengths)[-2:]]]
    assert len(chosen) == len(np.unique(chosen)) == 4
    plan = data.plan_batches(chosen, 2048, 16)
    model = Ranker(c["cfg"]).to(c["dev"]).eval()
    model.load_state_dict(c["pack"]["model"])
    output = score(model, data, chosen)
    checked = 0
    with (
        torch.inference_mode(),
        tf32_matmul(True),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for ids in plan:
            b = memory_batch(data.gather(ids), c["dev"])
            rows = b.candidate_row[b.candidate_mask].cpu().numpy()
            manual = model(b)[b.candidate_mask].float().cpu().numpy()
            np.testing.assert_array_equal(output[rows], manual)
            checked += len(rows)
    b = memory_batch(data.gather(chosen), c["dev"])
    logits = torch.zeros_like(b.target, requires_grad=True)
    full = listwise_loss(logits, b.target, b.candidate_mask, logical_feeds)
    halves = sum(
        listwise_loss(logits[s], b.target[s], b.candidate_mask[s], logical_feeds)
        for s in (slice(0, 2), slice(2, 4))
    )
    a = torch.autograd.grad(full, logits, retain_graph=True)[0]
    d = torch.autograd.grad(halves, logits)[0]
    torch.testing.assert_close(full, halves, atol=1e-6, rtol=0)
    torch.testing.assert_close(a, d, atol=1e-7, rtol=0)
    json_out(
        c["out"] / "gpu-staging-check.json",
        {
            "known_fit_feeds": chosen.tolist(),
            "candidate_counts": data.feed_sizes[chosen].tolist(),
            "output_rows_checked": checked,
            "array_equal_to_direct": True,
            "full_ce": full.item(),
            "two_physical_halves_ce": halves.item(),
            "max_logit_gradient_delta": (a - d).abs().max().item(),
            "peak_cuda_reserved": torch.cuda.max_memory_reserved(),
        },
    )
