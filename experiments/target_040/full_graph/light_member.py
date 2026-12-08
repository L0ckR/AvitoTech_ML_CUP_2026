"""Train chronological-block rankers with light exposure or full graph and slate context."""
import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch
from avito_ranker.features.names import EXPOSURE_INPUT, FEED_CONTEXT_INPUTS
from avito_ranker.model import InputView, Ranker, RankerConfig

from experiments.target_039.large_signal_search.retrieved_history_ranker import domain, inputs, muon
from ..donors import NAMES as GRAPH_NAMES
from ..reference_inputs import blocks, exposure, prior_audience, sequence
from . import pool, train
from .context_blocks import CONTEXT, ContextBlock
from .context_student import exclude_users


RELATIVE_ACTIVITY = ("seq_inv20", "prior_hist_all")


def light_model(width, seed, device):
    torch.manual_seed(seed)
    names = [*inputs.NAMES, *FEED_CONTEXT_INPUTS, EXPOSURE_INPUT]
    view = InputView.from_rows([dict(file=k, scaling="clip_10") for k in names])
    return Ranker(RankerConfig(view=view, d_model=width, n_heads=4)).to(device)


class ChronologicalData:
    def __init__(self, args):
        self.device = args.device
        self.sources = {s:blocks.Source(s) for s in ("train", "val", "test")}
        self.files = {s:range(len(blocks.order(len(src.n), s))) for s,src in self.sources.items()}
        self.excluded = exclude_users()

    def schedule(self, epochs):
        first = blocks.order(len(self.sources["train"].n), "train")
        return np.concatenate([first, *[np.random.default_rng(9691+i).permutation(len(first))
                                       for i in range(1, epochs)]]).tolist()

    @staticmethod
    def exploration(shard):
        return shard.probability

    def prepare(self, model, split, part):
        block = self.load_block(split, part)
        block.s.probability = block.probability
        if split == "train" and getattr(self, "teachers", None):
            self.teachers.attach(model, block, self.sources[split], part)
        return block.s, block.block, block.bank, train.BoundModel(model, block.context)


class LightData(ChronologicalData):
    model_factory = staticmethod(light_model)

    def __init__(self, args):
        super().__init__(args)
        self.receipt = exposure.OUT/"receipt.json"
        proof = json.loads(self.receipt.read_text())
        self.exposures = {}
        for s in self.sources:
            path = exposure.OUT/(s+".npy")
            if pool.digest(path) != proof["sha256"][s]:
                raise ValueError("Changed exposure data")
            self.exposures[s] = np.load(path, mmap_mode="r", allow_pickle=False)

    def lineage(self):
        return dict(view="local slate context and clipped causal exposure", exposure_sha=pool.digest(self.receipt),
                    context_columns=list(FEED_CONTEXT_INPUTS), block_size=blocks.BLOCK)

    def load_block(self, split, part):
        return ContextBlock(self.sources[split], part, self.device, exposure=self.exposures[split])


class RecurrentRanker(Ranker):
    """The open solution's packed bidirectional history GRU and residual normalization."""
    def __init__(self, config):
        super().__init__(config)
        d = config.d_model
        self.gru = torch.nn.GRU(d, d//2, batch_first=True, bidirectional=True)
        self.gru_norm = torch.nn.LayerNorm(d)

    def _context(self, batch):
        context, mask = super()._context(batch)
        h = context[:, 1:]
        length = batch.history_length.clamp_min(1).to(device="cpu", dtype=torch.long)
        with torch.autocast(h.device.type, enabled=False):
            packed = torch.nn.utils.rnn.pack_padded_sequence(h.float(), length, batch_first=True, enforce_sorted=False)
            outputs, _ = self.gru(packed)
            padded, _ = torch.nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True, total_length=h.shape[1])
        return torch.cat([context[:, :1], self.gru_norm(h+padded.to(h.dtype))], dim=1), mask


class FullData(ChronologicalData):
    def __init__(self, args):
        super().__init__(args)
        self.recurrent = args.view == "gru"
        self.audiences = {}
        self.mask_audience = getattr(args, "mask_audience", False)
        self.audience_receipt = None
        if args.view == "typed":
            receipt = prior_audience.OUT/"receipt.json"
            stats = json.loads(receipt.read_text())
            for split, checksum in stats["files"].items():
                path = prior_audience.OUT/(split+".npy")
                if pool.digest(path) != checksum:
                    raise ValueError("Prior-day event counts differ from the verified source")
                self.audiences[split] = np.load(path, mmap_mode="r", allow_pickle=False)
            self.audience_receipt = pool.digest(receipt)
        self.anchor = getattr(args, "graph_init", None)
        self.anchor_sha = None
        if self.anchor is not None:
            self.anchor_sha = pool.digest(self.anchor)
            meta = json.loads(self.anchor.with_name(self.anchor.stem+"-val.json").read_text())
            if meta["model_sha256"] != self.anchor_sha or self.recurrent:
                raise ValueError("Warm start needs a matching attention checkpoint")
        names = [*inputs.NAMES, *GRAPH_NAMES, *CONTEXT]
        if self.audiences:
            names.extend(prior_audience.NAMES)
        self.relative_activity = getattr(args,"relative_activity",False)
        self.view = InputView.from_rows([dict(file=k,scaling="clip_10",rank_and_z=self.relative_activity and k in RELATIVE_ACTIVITY)
                                         for k in names])
        self.teachers = None
        if getattr(args,"teacher",None):
            from .teacher_targets import TeacherPool
            self.teachers = TeacherPool(args.teacher, self.view, self.excluded, args.device)

    def model_factory(self, width, seed, device):
        torch.manual_seed(seed)
        cfg = RankerConfig(view=self.view, d_model=width, n_heads=4, n_history_layers=int(not self.recurrent))
        cls = RecurrentRanker if self.recurrent else Ranker
        return cls(cfg).to(device)

    def lineage(self):
        result = dict(view="graph, local slate context and causal co-visits", encoder="gru" if self.recurrent else "attention",
                    sequence_kernel_sha=json.loads((sequence.OUT/"eval-32.json").read_text())["upstream_kernel_sha"],
                    graph_sha=self.sources["train"].donors.signature, context_columns=CONTEXT, block_size=blocks.BLOCK)
        if self.audience_receipt:
            result.update(audience_sha=self.audience_receipt, audience_inputs=list(prior_audience.NAMES),
                          mask_audience=self.mask_audience)
        if self.relative_activity:
            result["relative_activity"] = list(RELATIVE_ACTIVITY)
        if self.anchor_sha:
            result.update(warm_start_sha=self.anchor_sha, warm_start_file=str(self.anchor))
        if self.teachers is not None:
            result["teacher_pool"] = self.teachers.recipe
        return result

    def load_block(self, split, part):
        block = ContextBlock(self.sources[split], part, self.device, full_inputs=True, audience=self.audiences.get(split))
        if self.mask_audience:
            block.context[:, -len(prior_audience.NAMES):] = 0
        return block

    @torch.no_grad()
    def initialize(self, model):
        if self.anchor is None:
            return
        config = json.loads((self.anchor.parent/"config.json").read_text())
        before = [n["file"] for n in config["model"]["view"]["inputs"]]
        after = [c.file for c in model.config.view.columns]
        if before != [*inputs.NAMES, *GRAPH_NAMES] or after[:len(before)] != before:
            raise ValueError("The earlier graph columns must be the prefix of the enlarged view")
        state = torch.load(self.anchor, map_location="cpu", weights_only=True)["model"]
        new = model.state_dict()
        if new.keys() != state.keys():
            raise ValueError("Unexpected graph checkpoint architecture")
        width = len(state["dense_mean"])
        for k, tensor in state.items():
            dst = new[k]
            if k in ("dense_mean", "dense_std"):
                dst[:width].copy_(tensor)
            elif k in ("dense_mlp.0.weight", "wide.weight"):
                dst.zero_()
                dst[:, :width].copy_(tensor)
            else:
                if tensor.shape != dst.shape:
                    raise ValueError(f"Unexpected shape for warm-start parameter {k}")
                dst.copy_(tensor)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("train", "val", "test"))
    p.add_argument("--view", choices=("light", "full", "typed", "gru"), default="light")
    p.add_argument("--graph-init", type=Path)
    p.add_argument("--peak-lr",type=float,default=.002,help="Peak learning rate for the two source optimizers")
    p.add_argument("--teacher", nargs=2, action="append", metavar=("CHECKPOINT","WEIGHT"))
    p.add_argument("--mask-audience", action="store_true")
    p.add_argument("--relative-activity",action="store_true",help="Include within-feed ranks and z-scores of co-visits and audience")
    p.add_argument("--fixed-slots", type=int, help="Maximum padded candidates per physical training batch")
    p.add_argument("--match-batches",type=Path,help="Replay physical batches from the matched source arm")
    p.add_argument("--match-through",type=int,help="Number of committed reference blocks to freeze for paired training")
    p.add_argument("--run", type=Path)
    p.add_argument("--raw", type=Path, default=Path(".cache/target040/raw/competition"))
    p.add_argument("--donors", type=Path, default=Path(".cache/target040/donors"))
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--seed", type=int, default=907)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--stop", type=int, default=3078)
    p.add_argument("--step", type=int)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    p.add_argument("--microbatch", type=int, default=96)
    p.add_argument("--cuda-memory-gib", type=float, default=4.)
    p.set_defaults(cuda_graph_muon=True, normalization="independent")
    args = p.parse_args()
    if args.graph_init and args.view not in ("full","typed"):
        p.error("--graph-init applies only to full or typed attention models")
    if not np.isfinite(args.peak_lr) or args.peak_lr<=0:
        p.error("Peak learning rate must be finite and positive")
    if args.teacher and (args.action != "train" or args.view not in ("full","typed") or args.mask_audience or args.run is None):
        p.error("Use a separate --run with an unmasked full or typed training view for teacher targets")
    if args.mask_audience and args.view != "typed":
        p.error("--mask-audience needs the paired typed view")
    if args.relative_activity and (args.action!="train" or args.view!="typed" or args.mask_audience or args.run is None):
        p.error("Use a separate unmasked typed training run for relative activity")
    if args.fixed_slots is not None and args.fixed_slots < 300:
        p.error("A physical training batch must hold any one complete feed")
    if bool(args.match_batches) != bool(args.match_through) or (args.match_batches and
            (args.action!="train" or args.run is None or args.match_through<args.stop or args.run==args.match_batches)):
        p.error("Use a separate training run and a completed reference covering every requested block")
    if args.mask_audience and args.run is None:
        p.error("Pass a separate --run for the masked control")
    args.run = args.run or Path(f".cache/target040/{args.view}{args.width}-{args.seed}")
    args.run.mkdir(parents=True, exist_ok=True)
    domain.CACHE = args.donors/"policy"
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1., args.cuda_memory_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
    with (args.run/(args.action+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action != "train":
            cfg = json.loads((args.run/"config.json").read_text())
            args.width, args.seed = cfg["width"], cfg["seed"]
            args.view = {"gru":"gru", "attention":"full", None:"light"}[cfg.get("encoder")]
            if "audience_sha" in cfg:
                args.view = "typed"
                args.mask_audience = cfg.get("mask_audience", False)
            args.relative_activity = bool(cfg.get("relative_activity"))
            if args.step is None:
                p.error("--step is required for inference")
        data = LightData(args) if args.view == "light" else FullData(args)
        per_epoch = len(data.files["train"])
        args.milestones = sorted({*train.MILESTONES, *[per_epoch*i for i in range(1,args.epochs+1)]})
        model = data.model_factory(args.width, args.seed, args.device)
        if args.action == "train":
            train.train(args, data, model, muon.make_optimizers(model))
        elif args.action == "val":
            train.score(args, model, data, args.step)
        else:
            print(train.forecast(args, model, data, "test", args.step), flush=True)
