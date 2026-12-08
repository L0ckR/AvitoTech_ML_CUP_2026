"""Interrupt and resume the native loop on both sides of an epoch boundary."""
from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.features.trajectory_encoder import files, train
from avito_ranker.features.trajectory_encoder.tables import ItemTables
from . import encoder_memory as memory
from .encoder_resume import Snapshots, resumable


class MiniItems:
    rep = ItemTables.rep

    def __init__(self, device, *_args, **_kwargs):
        self.n_id = 79
        n = self.n_id+1
        rng = np.random.default_rng(23)
        self.tab = memory.HostArray(rng.integers(-127,128,(n,128),dtype=np.int8),device)
        self.has = torch.ones(n,dtype=torch.bool,device=device)
        self.slot = torch.arange(n,dtype=torch.int32,device=device)
        self.corpus_items = self.slot
        self.cat = self.slot%8
        self.logq = torch.zeros(n,device=device)

    def set_sampling_correction(self,*_args):
        pass


class MiniCorpus:
    def __init__(self,device,*_args):
        self.lens_np = np.arange(2,15)
        self.lens = torch.as_tensor(self.lens_np,device=device)
        self.off = torch.as_tensor(np.r_[0,self.lens_np.cumsum()],device=device)
        rng = np.random.default_rng(88)
        self.item = torch.as_tensor(rng.integers(0,80,int(self.off[-1]),dtype=np.int32),device=device)
        self.et,self.es = self.item%8+1,self.item%5
        self.tgt = {"new":self.item}
        self.feed_opens = torch.stack([self.item.roll(k) for k in range(4)],1)
        self.start_tgt = {h:self.item[:len(self.lens)] for h in train.HEADS}

    def batches(self,_budget,rng,_oversampling):
        return np.array_split(rng.permutation(len(self.lens)),4)


class Interrupted(Exception):
    pass


class Interruptible(Snapshots):
    def __init__(self,folder,cut):
        super().__init__(folder,dict(model="fixture"),lambda *_:None,folder.parent/"save")
        self.cut = cut

    def after_step(self, step, *args):
        if step == self.cut:
            (self.reload_request if self.cut==4 else self.request).touch()
        super().after_step(step,*args)
        if step == self.cut:
            raise Interrupted


def compare(folder,device):
    recipe = tomllib.loads(files.recipe_file().read_text())
    recipe["model"].update(d=48,layers=1,heads=6)
    recipe["variants"]["id128_bias"]["d_id"] = 8
    recipe["training"].update(epochs=3,max_positions=32,negatives_feed_open=12,negatives_new_item=4,negatives_uniform=8)
    def run(state=None):
        with ExitStack() as stack:
            stack.enter_context(memory.offloaded(folder/"moments"))
            stack.enter_context(patch.object(train,"ItemTables",MiniItems))
            stack.enter_context(patch.object(train,"CorpusOnGpu",MiniCorpus))
            if state:
                stack.enter_context(resumable(state))
            model = train.fit_encoder("all","id128_bias",recipe,device,lambda _s:None)
        rng = torch.cuda.get_rng_state(device) if device.type=="cuda" else torch.get_rng_state()
        return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},rng

    baseline,expected_rng = run()
    results = {}
    for cut in (1,4,6):
        saved = folder/f"cut-{cut}"
        try:
            run(Interruptible(saved,cut))
        except Interrupted:
            pass
        except SystemExit as exc:
            assert cut==4 and exc.code==75 and not (folder/"reload-request").exists()
        assert json.loads((saved/"current.json").read_text())["step"]==cut
        resume=Interruptible(folder/"new-store" if cut==4 else saved,None)
        if cut==4:
            resume.fallback=saved/"current.json"
        resumed,actual_rng = run(resume)
        assert torch.equal(expected_rng,actual_rng)
        errors = {k:float((baseline[k]-v).abs().max()) for k,v in resumed.items()}
        if max(errors.values())>2e-6:
            raise ValueError((device,cut,sorted(errors.items(),key=lambda v:-v[1])[:4]))
        results[cut] = max(errors.values())
    return results


if __name__=="__main__":
    torch.set_num_threads(2)
    record = dict(epochs=3,batches_per_epoch=4,variant="id128_bias",rng_equal=True,reload_step=4)
    with TemporaryDirectory() as temp:
        for kind in ("cpu","cuda"):
            directory = Path(temp)/kind
            directory.mkdir()
            record[kind+"_max_parameter_errors"] = compare(directory,torch.device(kind))
    Path(__file__).with_name("encoder-resume-check.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)
