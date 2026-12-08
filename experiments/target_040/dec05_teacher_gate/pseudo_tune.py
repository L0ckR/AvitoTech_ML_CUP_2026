"""Use earlier train histories as a second ranking task in the matched 16k native pilot."""
import gc
import json

import numpy as np
import torch
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.training.loss import listwise_loss

from ..dec04_readout.ridge import score, zscore
from ..dec04_stack import scores
from ..dec05_history_choice.evaluate import RICH
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_views.evaluate import ANCHOR, SOURCE
from ..fdx_pilot import blend
from ..fdx_pilot.pseudo import PseudoSlates
from . import student

OUT = student.DEST / "history-aux"
ARMS = ("history_target", "history_permuted")


class HistoryAuxiliary:
    def __init__(self, data, device, arm):
        self.sampler = PseudoSlates(data, student.SEED)
        self.head = self.sampler.make_head().to(device)
        self.permute = arm == "history_permuted"
        self.rng = torch.Generator().manual_seed(student.SEED + 710)
        self.counts = {"valid":0, "same_category_negative":0}

    def draw(self, batch):
        synthetic, _ = self.sampler.build(batch)
        if synthetic is None:
            return None
        valid = synthetic.target[:,0].bool().clone()
        eligible = synthetic.candidate_mask.clone()
        eligible[:,0] = False
        same = eligible & (synthetic.candidate_category == synthetic.candidate_category[:,:1])
        self.counts["valid"] += int(valid.sum())
        self.counts["same_category_negative"] += int((valid & same.any(1)).sum())
        if self.permute:
            pool = torch.where(same.any(1,keepdim=True), same, eligible)
            choice = torch.rand(pool.shape, generator=self.rng).masked_fill(~pool,-1).argmax(1)
            synthetic.target.zero_()
            synthetic.target[torch.arange(len(choice)),choice] = valid.to(synthetic.target.dtype)
        return synthetic

    def backward(self, model, batch, device):
        # Additional dropout draws must not change subsequent real-slate microbatches.
        with torch.random.fork_rng(devices=[device]):
            batch = student.memory_batch(batch, device)
            dense = model.dense_features(batch)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                prediction = model(batch,dense) + self.head(batch.candidate_unit,batch.candidate_category)
            (.30*listwise_loss(prediction,batch.target,batch.candidate_mask,student.BATCH)).backward()

    def state(self):
        return {"head":self.head.state_dict(), "draw":self.sampler.generator.get_state(),
                "permutation":self.rng.get_state(), "counts":self.counts}

    def restore(self, state):
        self.head.load_state_dict(state["head"])
        self.sampler.generator.set_state(state["draw"])
        self.rng.set_state(state["permutation"])
        self.counts = state["counts"]


def report(area=OUT, arms=ARMS):
    actual, permuted = arms
    v,g,labels,t,keys,masks,_ = split_data()
    u,f,y = v["user_id"].to_numpy(),v["feed_id"].to_numpy(),labels["target"].to_numpy()
    counts = [json.loads((area/f"{a}-counts.json").read_text()) for a in arms]
    if counts[0] != counts[1] or counts[0]["valid"]==0:
        raise ValueError("Treatment and control did not draw the same source histories")
    result = {"matched_draws":counts[0], "transfer_share":.125}
    for mode in ("oof","temporal","test"):
        split = "test" if mode=="test" else "val"
        n = (t if split=="test" else v)["M"].to_numpy()
        raw = {a:np.load(area/f"{a}-{split}.npy") for a in arms}
        raw["without_pseudo"] = np.load(student.OUT/f"original_logged-{split}.npy")
        base = zscore(np.load(ANCHOR/f"{mode}.npy"),n)
        averaged = zscore(zscore(np.load(SOURCE/f"early-{split}.npy"),n),n)
        raw["anchor"] = .875*base + .125*averaged
        raw["fixed"] = raw["anchor"] + .125*(zscore(raw[actual],n)-zscore(raw["without_pseudo"],n))
        if mode=="test":
            result["submission"] = blend.serialize_submission(area/"submission.parquet",raw["fixed"],keys,blend.TEMPLATE)
            break
        sel = masks["all" if mode=="oof" else "late"]
        per = {k:score(n,y,a)[sel] for k,a in raw.items()}
        vals = {}
        for k,a in raw.items():
            obs,sig = scores.official_report(labels,a,v,g,{"held":sel})
            np.testing.assert_allclose(obs["held"],per[k].mean(),rtol=0,atol=2e-10)
            vals[k] = obs["held"]
        for a,b in ((actual,permuted),(actual,"without_pseudo"),("fixed","anchor")):
            vals[a+"_minus_"+b] = blend.pair(per[a],per[b],u[sel],f[sel])
        result[mode],result["organizer"] = vals,sig
    (area/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result,flush=True)


def main(area=OUT, arms=ARMS, *, sequence=False, buyer=False):
    area.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    _,total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(1.7*1024**3/total)
    name = json.loads((RICH/"exam-adapted/teacher-choice.json").read_text())["checkpoint"]
    parent = RICH/f"exam-adapted/{name}.pt"
    state = torch.load(parent,map_location="cpu",weights_only=True,mmap=True)
    cfg = RankerConfig.from_dict(state["config"])
    bare = InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    if not all((area/f"{a}.pt").is_file() for a in arms):
        student.train(state,cfg,bare,device,parent,pseudo=not (sequence or buyer),sequence=sequence,buyer=buyer)
    gc.collect()
    torch.cuda.empty_cache()
    student.export_predictions(cfg,bare,device,area,arms)
    report(area,arms)


if __name__=="__main__":
    main()
