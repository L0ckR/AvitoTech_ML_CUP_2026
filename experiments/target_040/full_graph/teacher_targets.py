"""Generate feed-centred logits from frozen, source-only rankers for a full-view student."""
from dataclasses import replace
import fcntl
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from avito_ranker.data.loader import plan_batches
from avito_ranker.features.exposure import cap_and_log
from avito_ranker.features.names import EXPOSURE_INPUT
from avito_ranker.model import Ranker, RankerConfig
from avito_ranker.model.dense import N_COMPUTED_COLUMNS
from avito_ranker.training.teacher import centre_per_feed
from neural_prepare import write_json

from ..reference_inputs import exposure
from . import pool


class TeacherPool:
    def __init__(self, teachers, student_view, excluded, device):
        from .light_member import RecurrentRanker

        self.device = device
        self.members = []
        self.exposures = None
        names = [c.file for c in student_view.columns] + [EXPOSURE_INPUT]
        if len(set(names)) != len(names) or any(c.scaling != "clip_10" or not c.keep_raw for c in student_view.columns):
            raise ValueError("The student must provide distinct raw full-view features")
        self.raw_width = N_COMPUTED_COLUMNS + student_view.n_inputs
        excluded_sha = hashlib.sha256(excluded.tobytes()).hexdigest()
        evidence = []
        for filename, fraction in teachers:
            w = float(fraction)
            if not np.isfinite(w) or w <= 0:
                raise ValueError("A teacher weight must be positive and finite")
            file = Path(filename)
            cfg = json.loads((file.parent/"config.json").read_text())
            score = json.loads(file.with_name(file.stem+"-val.json").read_text())
            sha = pool.digest(file)
            if score["model_sha256"] != sha or cfg["excluded_sha"] != excluded_sha:
                raise ValueError("A teacher differs from its validation checkpoint or excluded buyers")
            if cfg.get("mask_audience") or cfg.get("teacher_pool"):
                raise ValueError("The teacher must be a click-trained, unmasked source model")
            model_cfg = RankerConfig.from_dict(cfg["model"])
            if any(c.scaling != "clip_10" or c.rank_and_z or not c.keep_raw for c in model_cfg.view.columns) or model_cfg.n_finetune_extras:
                raise ValueError("Unexpected derived inputs or adapted model in the teachers")
            cls = RecurrentRanker if cfg.get("encoder") == "gru" else Ranker
            model = cls(model_cfg).to(device).eval().requires_grad_(False)
            model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["model"], strict=True)
            fields = [c.file for c in model_cfg.view.columns]
            selected = [*range(N_COMPUTED_COLUMNS), *[N_COMPUTED_COLUMNS + names.index(k) for k in fields]]
            if EXPOSURE_INPUT in fields and self.exposures is None:
                receipt = json.loads((exposure.OUT/"receipt.json").read_text())
                self.exposures = {}
                for split in ("train", "val"):
                    a = exposure.OUT/(split+".npy")
                    if pool.digest(a) != receipt["sha256"][split]:
                        raise ValueError("Teacher exposure differs from its verified earlier-day feature")
                    self.exposures[split] = np.load(a, mmap_mode="r")
            if EXPOSURE_INPUT in fields and cfg["exposure_sha"] != pool.digest(exposure.OUT/"receipt.json"):
                raise ValueError("The light teacher used a different exposure table")
            self.members.append((model,torch.tensor(selected, device=device),w))
            evidence.append(dict(checkpoint=str(file), sha256=sha, fraction=w))
        if not np.isclose(sum(t[2] for t in self.members), 1., atol=1e-7, rtol=0):
            raise ValueError("Teacher weights must sum to one")
        self.recipe = dict(members=evidence, click_weight=.5, per_feed_centring=True,
                           domain="original training mixture", precision="bfloat16 forwards, float64 logit sum",
                           device=device, excluded_sha=excluded_sha, algorithm=2)
        stamp = hashlib.sha256(json.dumps(self.recipe,sort_keys=True).encode()).hexdigest()
        self.folder = Path(".cache/target040/teacher-scores") / stamp
        self.folder.mkdir(parents=True,exist_ok=True)

    @torch.no_grad()
    def logits(self, student, block, src, part, ids=None):
        s = block.s
        ids = np.arange(len(s)) if ids is None else np.asarray(ids)
        scores = np.full(len(s.iid), np.nan, dtype="f4")
        if self.exposures is not None:
            _, cr, _ = src.ranges(part)
            values = cap_and_log(self.exposures[src.split][cr]).astype("f2")
            pop = torch.as_tensor(values, device=self.device)
        for take in plan_batches(s.size, ids, max_candidates=4800, max_feeds=64):
            b = replace(block.gather(take), target=None, position=None)
            wide = student.dense_features(b)[...,:self.raw_width]
            mask, rows = b.candidate_mask, b.candidate_row
            if self.exposures is not None:
                extra = pop[rows].float().masked_fill(~mask,0)
                wide = torch.cat((wide, extra.unsqueeze(-1)), -1)
            total = torch.zeros(mask.shape, device=self.device, dtype=torch.float64)
            with torch.autocast(self.device,dtype=torch.bfloat16):
                for model, selected, weight in self.members:
                    total.add_(model(b, wide.index_select(-1,selected)).double(), alpha=weight)
            scores[rows[mask].cpu().numpy()] = total[mask].float().cpu().numpy()
        return scores

    def attach(self, student, block, src, part):
        """Attach soft targets only to the device training block, keeping native click arrays intact."""
        with (self.folder/f"{part:04d}.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            logits = self.cached_logits(student,block,src,part)
        targets = soft_targets(block.s, logits)
        block.block.tensors["target"] = torch.tensor(targets,device=self.device)

    def cached_logits(self, student, block, src, part):
        s = block.s
        cache = self.folder/f"{part:04d}.npy"
        receipt = cache.with_suffix(".json")
        coords = hashlib.sha256(s.feed.tobytes() + s.size.tobytes() + s.iid.tobytes()).hexdigest()
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved["coordinates"] != coords or saved["sha256"] != pool.digest(cache):
                raise ValueError("Teacher cache coordinates or scores changed")
            logits = np.load(cache,allow_pickle=False)
        else:
            logits = self.logits(student,block,src,part)
            if not np.isfinite(logits).all():
                raise ValueError("Missing frozen teacher outputs")
            logits = centre_per_feed(logits.astype("f8"),s.offset[:-1],s.size).astype("f4")
            with NamedTemporaryFile(dir=self.folder,suffix=".npy",delete=False) as out:
                np.save(out,logits,allow_pickle=False)
                stage = Path(out.name)
            stage.replace(cache)
            write_json(receipt,dict(coordinates=coords,sha256=pool.digest(cache)))
        return logits


def soft_targets(s, logits):
    if logits.shape != s.target.shape or not np.isfinite(logits).all():
        raise ValueError("Teacher needs one finite logit per candidate")
    start, n = s.offset[:-1], s.size
    exponent = np.exp(logits.astype("f8") - np.repeat(np.maximum.reduceat(logits,start),n))
    probabilities = exponent / np.repeat(np.add.reduceat(exponent,start),n)
    positives = np.add.reduceat(s.target,start,dtype="i4")
    if np.any(positives < 1) or s.target.min() < 0 or s.target.max() > 1:
        raise ValueError("Expected official binary targets with at least one positive per source feed")
    mixed = (.5 * probabilities + .5 * s.target / np.repeat(positives,n)).astype("f4")
    np.testing.assert_allclose(np.add.reduceat(mixed,start,dtype="f8"),1.,atol=7e-8,rtol=0)
    return mixed


@torch.no_grad()
def audit(teachers, output, relative_activity=False):
    from types import SimpleNamespace
    from avito_ranker.data.flatten import rows_of_feeds
    from avito_ranker.training.loss import distillation_target
    from ..reference_inputs.blocks import order
    from .context_blocks import CONTEXT, ContextBlock
    from .light_member import FullData, LightData

    torch.set_num_threads(2)
    data = FullData(SimpleNamespace(view="typed",device="cpu",relative_activity=relative_activity))
    src = data.sources["train"]
    part = int(order(len(src.n),"train")[0])
    block = data.load_block("train",part)
    s = block.s
    ids = np.unique(np.r_[np.argsort(s.hlen,kind="stable")[::65],np.argmax(s.size),np.argmin(s.size)])
    rows = rows_of_feeds(s.offset[ids],s.size[ids])
    engine = TeacherPool(teachers,data.view,data.excluded,"cpu")
    student = data.model_factory(192,1537,"cpu")
    actual = engine.logits(student,block,src,part,ids)[rows]
    oracle = np.zeros(len(s.iid),dtype="f8")
    for (model,_,weight), (filename,_) in zip(engine.members,teachers,strict=True):
        cfg = json.loads((Path(filename).parent/"config.json").read_text())
        if "exposure_sha" in cfg:
            native = LightData(SimpleNamespace(device="cpu")).load_block("train",part)
        elif "context_columns" in cfg:
            native = ContextBlock(src,part,"cpu",full_inputs=True,audience=data.audiences["train"]
                                  if "audience_sha" in cfg else None)
        else:
            native = ContextBlock(src,part,"cpu",np.zeros(len(CONTEXT),"f4"),np.ones(len(CONTEXT),"f4"))
        for take in plan_batches(s.size,ids,max_candidates=4800,max_feeds=64):
            b = native.gather(take)
            dense = model.dense_features(b)
            with torch.autocast("cpu",dtype=torch.bfloat16):
                expected = model(b,dense)
                perturbed = model(replace(b, target=1-b.target, position=b.position.flip(1)),dense)
            torch.testing.assert_close(perturbed,expected,atol=0,rtol=0)
            mask = b.candidate_mask
            oracle[b.candidate_row[mask].numpy()] += weight * expected[mask].double().numpy()
    reference = oracle[rows].astype("f4")
    np.testing.assert_allclose(actual,reference,rtol=0,atol=2e-6)
    subset = SimpleNamespace(size=s.size[ids],offset=np.r_[0,s.size[ids].cumsum()],target=s.target[rows])
    mixed = soft_targets(subset,actual)
    expected = []
    for lo, hi in zip(subset.offset[:-1],subset.offset[1:],strict=True):
        y = torch.from_numpy(subset.target[lo:hi].copy()).float()[None]
        scores = torch.from_numpy(reference[lo:hi])[None]
        expected.extend(distillation_target(y,scores,torch.ones_like(y,dtype=torch.bool),.5)[0].tolist())
    np.testing.assert_allclose(mixed,expected,rtol=0,atol=2e-7)
    info = dict(recipe=engine.recipe,feeds=len(ids),candidates=len(rows),split="train",part=part,
                max_logit_error=float(np.max(np.abs(reference-actual))),
                max_soft_target_error=float(np.max(np.abs(np.asarray(expected)-mixed))),
                permuted_positions_and_reversed_labels_invariant=True)
    if relative_activity:
        info["student_relative_columns"]=[data.view.columns[j].file for j in data.view.ranked]
    write_json(output,info)
    print(info,flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--teacher",nargs=2,action="append",required=True,metavar=("CHECKPOINT","WEIGHT"))
    p.add_argument("--relative-activity",action="store_true")
    p.add_argument("--output",type=Path,default=Path(__file__).with_name("teacher-audit.json"))
    args = p.parse_args()
    audit(args.teacher,args.output,args.relative_activity)
