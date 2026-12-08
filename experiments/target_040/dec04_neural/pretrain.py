"""Train the sequential encoder, then write frozen sequence features for both eval splits."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from avito_ranker.data.flatten import read_feeds, read_item_embeddings

from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import training_indices, write_array
from .content import RAW
from .sequence import LOW_NAMES, Sequence, WIDTH, WINDOW
from .sparse_ids import SparseIds
from .train import OUT, SEED, evaluation_split


CACHE = OUT.parent / "sequence"


def graph_teacher(panel):
    """Supervise content geometry on frequent source items using only the allowed buyer graph."""
    folder = Path(
        os.environ.get(
            "AVITO_COLLAB_CACHE",
            "/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_signal_cache/collaborative",
        )
    )
    roster = np.load(folder / "fit-fidx.npy")
    if not np.isin(roster, panel).all():
        raise ValueError(
            "The item graph must have been fitted inside the allowed train roster"
        )
    basis = np.load(folder / "basis.npz")
    rows = basis["emb_idx"]
    chosen = np.flatnonzero((rows >= 0) & (basis["frequency"] >= 5))
    chosen = np.random.default_rng(SEED).choice(
        chosen, min(524288, len(chosen)), replace=False
    )
    chosen = chosen[np.argsort(rows[chosen])]
    raw = torch.as_tensor(
        np.asarray(read_item_embeddings("train")[rows[chosen]]), device="cuda"
    )
    factor = np.load(folder / "latent.npy", mmap_mode="r")
    return (
        raw,
        torch.as_tensor(basis["categories"][chosen], device="cuda").long(),
        torch.as_tensor(factor[chosen], device="cuda").float(),
        hashlib.sha256(roster.astype("<i8")).hexdigest(),
    )


def event_batch(data, feeds, rng, history_sid=None):
    feed = torch.from_numpy(feeds).to(data.device)
    length = data.history_length[feed]
    window = length.clamp_max(WINDOW)
    # Choose one contiguous causal window per visit. Rotating the starting
    # position exposes early, middle and recent actions in long histories.
    start = torch.as_tensor(
        np.floor(
            rng.random(len(feeds))
            * (np.maximum(data.history_lengths[feeds] - WINDOW, 0) + 1)
        ),
        device=data.device,
    ).long()
    slot = torch.arange(WINDOW, device=data.device)[None]
    reverse = (window[:, None] - 1 - slot).clamp_min(0)
    rows = (data.history_offset[feed] + start)[:, None] + reverse
    ids = data.history_embedding_row[rows].long()
    valid = slot < window[:, None]
    content = (
        F.normalize(data.item_table[ids.clamp_min(0)].float(), dim=-1)
        * ((ids >= 0) & valid)[..., None]
    )
    events = (
        content,
        data.history_category[rows].long(),
        data.history_event_type[rows].long(),
        data.history_event_source[rows].long(),
        ids,
        valid,
    )
    return events, history_sid[rows].long() * valid if history_sid is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument(
        "--id-min-frequency",
        type=int,
        default=0,
        help="Positive threshold enables sparse identity residuals",
    )
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    cache = (
        OUT.parent / f"sequence-id{args.id_min_frequency}"
        if args.id_min_frequency
        else CACHE
    )
    cache.mkdir(exist_ok=True)
    table = read_feeds("train")
    panel = training_indices(len(table), 630242, 20261202)[:630241]
    vocabulary = (
        SparseIds(panel, args.id_min_frequency) if args.id_min_frequency else None
    )
    model = Sequence(vocabulary.frequency if vocabulary else None).cuda()
    if not args.score_only:
        buyers = np.concatenate(
            [read_feeds(s)["user_id"].to_numpy() for s in ("val", "test")]
        )
        allowed = ~np.isin(table["user_id"].to_numpy()[panel], buyers[buyers > 0])
        ids = panel[allowed]
        assert len(np.unique(panel)) == len(panel) <= len(table) // 5
        graph_content, graph_category, graph_factors, graph_sha = graph_teacher(panel)
        data = compact_subset(table, panel, RAW, torch.device("cuda"), 192)
        history_sid = (
            vocabulary.compact_train_history(table, panel, data) if vocabulary else None
        )
        valid_ids = np.flatnonzero(allowed & (data.history_lengths > 1))
        print(data.summary(), flush=True)
        batch = 192
        n = len(valid_ids)
        n_steps = args.epochs * math.ceil(n / batch)
        rng = np.random.default_rng(SEED)
        dense = [p for k, p in model.named_parameters() if k != "id_residual.weight"]
        optimizer = torch.optim.AdamW(dense, lr=0.0008, weight_decay=0.025, fused=True)
        sparse_optimizer = (
            torch.optim.SparseAdam(model.id_residual.parameters(), lr=0.015)
            if vocabulary
            else None
        )
        step = targets = 0
        for epoch in range(args.epochs):
            plan = rng.permutation(valid_ids)
            for i in range(0, n, batch):
                items, hot = event_batch(data, plan[i : i + batch], rng, history_sid)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, count = model.contrastive(
                        *items, stride=5, shift=step % 5, sparse_ids=hot
                    )
                    selected = torch.randint(len(graph_content), (1024,), device="cuda")
                    content = F.normalize(graph_content[selected].float(), dim=-1)
                    embedded = model.graph(
                        model.targets(content, graph_category[selected])
                    )
                    loss = loss + 0.4 * (
                        1
                        - F.cosine_similarity(
                            embedded.float(), graph_factors[selected], dim=-1
                        ).mean()
                    )
                optimizer.zero_grad(set_to_none=True)
                if sparse_optimizer:
                    sparse_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dense, 1.0)
                optimizer.param_groups[0]["lr"] = (
                    0.0008
                    * min(1, (step + 1) / 200)
                    * (0.1 + 0.9 * (1 + math.cos(math.pi * step / n_steps)) / 2)
                )
                optimizer.step()
                if sparse_optimizer:
                    sparse_optimizer.param_groups[0]["lr"] = optimizer.param_groups[0][
                        "lr"
                    ] * (0.015 / 0.0008)
                    sparse_optimizer.step()
                step += 1
                targets += count
                if step == 1 or step % 200 == 0:
                    value = loss.item()
                    if not math.isfinite(value):
                        raise ValueError(f"Nonfinite next-action loss at {step}")
                    print(
                        f"next-action step {step}/{n_steps} targets {targets} loss {value:.5f}",
                        flush=True,
                    )
            checkpoint = cache / f"encoder-epoch{epoch + 1}.pt"
            torch.save(model.state_dict(), checkpoint.with_suffix(".pending"))
            checkpoint.with_suffix(".pending").replace(checkpoint)
        proof = dict(
            roster=len(ids),
            active_histories=n,
            roster_sha256=hashlib.sha256(ids.astype("<i8")).hexdigest(),
            epochs=args.epochs,
            updates=step,
            next_action_targets=targets,
            window=WINDOW,
            novel_target="next unseen feed-originated open and next unseen item after a prefix, inside the source window",
            teacher="observed later source-train action within the same historical window",
            graph_roster_sha256=graph_sha,
            graph_items=len(graph_content),
        )
        if vocabulary:
            proof.update(
                minimum_frequency=args.id_min_frequency,
                warm_items=len(vocabulary.ids),
                id_dropout=0.4,
                log_frequency_weight=0.5,
                vocabulary_sha256=hashlib.sha256(
                    vocabulary.ids.astype("<i8")
                ).hexdigest(),
            )
        (cache / "pretrain.json").write_text(json.dumps(proof, indent=2))
        del (
            data,
            graph_content,
            graph_category,
            graph_factors,
            history_sid,
            optimizer,
            sparse_optimizer,
        )
        torch.cuda.empty_cache()
    else:
        model.load_state_dict(
            torch.load(cache / f"encoder-epoch{args.epochs}.pt", weights_only=True)
        )
    model.eval()
    for name in ("val", "test"):
        data = evaluation_split(name, 192)
        ids = vocabulary.eval_rows(name, data.device) if vocabulary else None
        values = torch.empty((data.n_candidates, 10), device="cuda")
        low_values = torch.empty((data.n_candidates, len(LOW_NAMES)), device="cuda")
        last_hidden = torch.empty((data.n_feeds, WIDTH), device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for feeds in data.plan_batches(np.arange(data.n_feeds), 8192, 128):
                b = data.gather(feeds)
                if ids is not None:
                    vocabulary.attach_batch(data, b, *ids)
                result, low, hidden = model.affinities(b, export=True)
                rows = b.candidate_row[b.candidate_mask]
                values[rows] = result[b.candidate_mask]
                low_values[rows] = low[b.candidate_mask]
                last_hidden[b.feed_index] = hidden
        out = values.cpu().numpy()
        assert np.isfinite(out).all()
        for field, array in (("low", low_values), ("hidden", last_hidden)):
            arr = array.cpu().numpy()
            assert np.isfinite(arr).all()
            write_array(cache / f"{name}-{field}.npy", arr)
        write_array(cache / f"{name}-sequence.npy", out)
        print(name, out.shape, flush=True)
        del data, values, low_values, last_hidden, out
    (cache / "exports.json").write_text(
        json.dumps(
            {
                "low": LOW_NAMES,
                "hidden": "feed-order causal state after last event; zero for empty history",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
