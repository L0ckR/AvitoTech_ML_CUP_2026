"""Present chronological feature blocks to the graph ranker with the native slate layout."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.features.names import FEED_CONTEXT_INPUTS
from avito_ranker.features.exposure import cap_and_log

from neural_prepare import write_json
from experiments.target_039.large_signal_search.retrieved_history_ranker import inputs
from experiments.target_039.large_signal_search.retrieved_history_ranker.grouped_adaptation.dataset import Slates
from experiments.target_039.large_signal_search.retrieved_history_ranker.history import compact_block
from experiments.target_039.large_signal_search.sequential_transducer.stage import pos_bins
from .. import raw_shards
from ..donors import NAMES as DONOR_NAMES
from ..reference_inputs.blocks import NAMES, NUMERIC, Source
from ..reference_inputs.sequence import OUT as SEQUENCE
from .train import make_model


CONTEXT = [*FEED_CONTEXT_INPUTS, "seq_inv20", "seq_exposure", "seq_norm"]
CONTEXT_COLS = [NAMES.index(name) for name in FEED_CONTEXT_INPUTS]
GRAPH_COLS = [NAMES.index(name) for name in DONOR_NAMES]


def extras(src, part, features):
    seq = np.load(SEQUENCE/src.split/f"{part:04d}.npy", allow_pickle=False)
    if seq.shape != (len(features), 3) or np.any(seq < 0):
        raise ValueError("Invalid source-day co-visit features")
    result = np.column_stack([features[:, CONTEXT_COLS], np.log1p(seq)]).astype("f4")
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite student features")
    return result


def training_moments(src, plan, banned):
    sums = np.zeros(len(CONTEXT), "f8")
    squares = np.zeros_like(sums)
    total = 0
    for part in plan:
        fr, _, _ = src.ranges(part)
        users = src.feeds["user_id"].to_numpy()[fr]
        keep = np.repeat(~np.isin(users, banned), src.n[fr])
        with np.load(src.cache(part), allow_pickle=False) as stored:
            values = extras(src, part, stored["features"])[keep].astype("f8")
        sums += values.sum(0)
        squares += (values * values).sum(0)
        total += len(values)
    mean = sums / total
    std = np.sqrt(np.maximum(0, squares / total - mean**2))
    return mean.astype("f4"), np.where(std > 1e-6, std, 1.).astype("f4")


class ContextBlock:
    def __init__(self, src, part, device, mean=None, std=None, *, exposure=None, full_inputs=False, audience=None):
        fr, cr, hr = src.ranges(part)
        with np.load(src.cache(part), allow_pickle=False) as stored:
            dense = stored["features"]
            self.probability = stored["exploration"] if src.split == "train" else None
        s = Slates(split=src.split, part=int(part), size=src.n[fr].astype("i4"), hlen=src.h[fr].astype("i2"))
        for key, name in (("feed", "feed_id"), ("uid", "user_id"), ("timestamp", "timestamp")):
            setattr(s, key, src.feeds[name].to_numpy()[fr])
        s.offset = np.r_[np.int32(0), s.size.cumsum(dtype="i4")]
        s.idx = src.values("cand_emb_idx", cr)
        s.iid = src.values("cand_item_id", cr)
        s.cat = src.values("cand_category_id", cr)
        s.x = np.column_stack([src.values("cand_" + name, cr) for name in NUMERIC])
        # 2*M <= 600. Storing rank/(2*M) in binary16 shifts its inverse by <0.15.
        if s.size.max() > 300:
            raise ValueError("Rank reconstruction exceeds its exact rounding range")
        s.rank2 = np.rint(dense[:, 5:10].astype("f4") * (2 * np.repeat(s.size, s.size)[:, None])).astype("u2")
        s.user = src.values("user_emb", fr)
        s.target = src.values("cand_target", cr) if src.split != "test" else np.full(len(s.iid), -1, "i1")
        if src.split == "train":
            s.pos = src.values("cand_pos", cr)
            s.pos_cell = pos_bins(s.pos, np.repeat(np.maximum.reduceat(s.pos, s.offset[:-1]), s.size))
        else:
            s.pos = np.full(len(s.iid), -1, "i2")
            s.pos_cell = np.zeros(len(s.iid), "u2")
        valid = np.arange(256)[None, :] < s.hlen[:, None]
        for key, name in (("hidx", "emb_idx"), ("hcat", "category_id"), ("htype", "event_type"),
                          ("hsource", "event_source")):
            values = src.values("hist_" + name, hr)
            padded = np.full(valid.shape, -1 if key == "hidx" else 0, values.dtype)
            padded[valid] = values
            setattr(s, key, padded)
        self.s = s
        self.block, self.bank = compact_block(s, src.bank, device)
        self.graph = None
        if full_inputs:
            columns = [dense[:, GRAPH_COLS], extras(src, part, dense)]
            if audience is not None:
                columns.append(np.log1p(audience[cr].astype("f4")))
            values = np.column_stack(columns).clip(-10, 10).astype("f2")
            self.context = torch.as_tensor(values, device=device)
        elif exposure is None:
            self.graph = torch.as_tensor(np.ascontiguousarray(dense[:, GRAPH_COLS]), device=device)
            self.context = torch.as_tensor(((extras(src, part, dense) - mean) / std).clip(-6, 6), device=device)
        else:
            values = np.column_stack([dense[:,CONTEXT_COLS], cap_and_log(exposure[cr])]).astype("f2")
            self.context = torch.as_tensor(values, device=device)

    def gather(self, ids):
        batch = inputs.convert(self.block, ids, self.bank, self.probability)
        context = self.context[batch.candidate_row].masked_fill(~batch.candidate_mask[..., None], 0)
        if self.graph is None:
            return replace(batch, inputs=torch.cat((batch.inputs, context.float()), dim=-1))
        graph = self.graph[batch.candidate_row].float().masked_fill(~batch.candidate_mask[..., None], 0)
        return replace(batch, inputs=torch.cat((batch.inputs, graph), dim=-1), finetune_extras=context)


@torch.inference_mode()
def parity(raw, split, part):
    src = Source(split)
    block = ContextBlock(src, part, "cpu", np.zeros(len(CONTEXT), "f4"), np.ones(len(CONTEXT), "f4"))
    counts = []
    net = make_model(192, 601, "cpu").eval()
    for index, path in enumerate(sorted((raw/split/"impressions").glob("part-*.parquet"))):
        table = pl.read_parquet(path).filter(pl.col("feed_id").is_in(block.s.feed.tolist())).head(16)
        if not len(table):
            continue
        native = raw_shards._RawShard(split, index, path, table, len(src.bank))
        lookup = {int(f): i for i, f in enumerate(block.s.feed)}
        take = np.asarray([lookup[int(f)] for f in native.feed])
        nblock, nbank = compact_block(native, src.bank, "cpu")
        p = None if split != "train" else block.probability[take]
        expected = inputs.convert(nblock, np.arange(len(native)), nbank, p)
        graph = torch.as_tensor(src.donors.for_shard(native, cache=False))[expected.candidate_row].float()
        graph = graph.clamp(-10, 10).masked_fill(~expected.candidate_mask[..., None], 0)
        expected = replace(expected, inputs=torch.cat((expected.inputs, graph), -1))
        actual = block.gather(take)
        rn = expected.candidate_row[expected.candidate_mask].numpy()
        rf = actual.candidate_row[actual.candidate_mask].numpy()
        np.testing.assert_array_equal(native.iid[rn], block.s.iid[rf])
        np.testing.assert_array_equal(native.rank2[rn], block.s.rank2[rf])
        for name in vars(expected):
            if name in ("candidate_row", "feed_index", "finetune_extras"):
                continue
            a, b = getattr(actual, name), getattr(expected, name)
            if b is not None:
                torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
        d1, d2 = net.dense_features(actual), net.dense_features(expected)
        torch.testing.assert_close(d1, d2, rtol=0, atol=0)
        torch.testing.assert_close(net(actual, d1), net(expected, d2), rtol=0, atol=0)
        counts.append((len(native), len(rn)))
        if sum(n for n, _ in counts) >= 50:
            break
    if not counts:
        raise ValueError("No native controls overlap the chronological block")
    return dict(split=split, part=int(part), feeds=sum(n for n, _ in counts),
                candidates=sum(n for _, n in counts), raw_parts=len(counts),
                candidate_keys_equal=True, doubled_ranks_equal=True, model_inputs_equal=True,
                dense_equal=True, float32_logits_equal=True)


if __name__ == "__main__":
    from ..reference_inputs.blocks import order
    torch.set_num_threads(2)
    raw = Path(".cache/target040/raw/competition")
    train_src = Source("train")
    checks = [parity(raw, "val", 0), parity(raw, "train", int(order(len(train_src.n), "train")[0]))]
    write_json(Path(__file__).with_name("context-parity.json"), checks)
    print(checks)
