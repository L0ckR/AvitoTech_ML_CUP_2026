"""Compare real-80 restoration, two subsequent steps, and adapter inputs on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from . import continue_graph as cg
from . import pair
from .adapter import CollabInput
from .check_pair import equal_tree
from .. import adapt, evaluate as ev, train
from ..domain import exploration
from ..history import load_shard


def states(opts):
    return [o.state_dict() for o in opts]


def main():
    torch.set_num_threads(1)
    native=train.vectors("train")
    assert native.offset==0 and native.dtype==np.int8 and native.flags.c_contiguous
    bank=torch.from_file(str(native.filename),shared=False,size=native.size,dtype=torch.int8).reshape(native.shape)
    excluded=pair.excluded_buyers()
    baseline_recipe,base,opts=pair.initial("cpu")
    history=pair.restore(pair.WORK/"paired.pt",baseline_recipe,base,opts)
    start=history[-1]["steps"]
    proof={"origin_sha":cg.PAIRED_SHA,"origin_index":history[-1]["index"],"origin_steps":start,
           "seed":42,"parts":[],"visits":[],"minibatch":2}
    with TemporaryDirectory() as folder:
        def reloaded():
            m=cg.GraphRun(42,"cpu",Path(folder))
            m.args.microbatch=2
            return m
        test=reloaded()
        exported,sha=cg.load_source_graph(42,80)
        assert sha==cg.PAIRED_SHA
        equal_tree(exported.state_dict(),base["real"].state_dict())
        equal_tree(test.model.state_dict(),base["real"].state_dict())
        equal_tree(states(test.opts),states(opts["real"]))
        stored=states(test.opts)
        proof["optimizer_tensors_at_origin"]=[sum(torch.is_tensor(v) for s in opt["state"].values()
                                                 for v in s.values()) for opt in stored]
        assert all(proof["optimizer_tensors_at_origin"])
        for i in (80,81):
            part=int(test.plan[i])
            shard=load_shard("train",part,cache_root=None)
            block=train.GPUBlock(shard,"cpu")
            eligible=np.flatnonzero(~np.isin(shard.uid,excluded)&(shard.size>=20)&(shard.size<=80))
            ids=np.random.default_rng(71269).choice(eligible,8,replace=False)
            p=exploration(shard)
            steps=test.steps
            graph=CollabInput(block)
            new=test.learn(shard,block,bank,graph,p,ids)
            old=pair.train_pair(shard,block,bank,p,ids,base,opts,steps,i,baseline_recipe,test.args)
            assert new["loss"]==old["loss"]["real"] and new["steps"]==old["steps"]
            equal_tree(test.model.state_dict(),base["real"].state_dict())
            equal_tree(states(test.opts),states(opts["real"]))
            test.persist()
            test=reloaded()
            equal_tree(test.model.state_dict(),base["real"].state_dict())
            equal_tree(states(test.opts),states(opts["real"]))
            proof["parts"].append(part)
            proof["visits"].append(len(ids))
        proof.update(final_steps=test.steps,source_weights_and_both_optimizer_states_bitwise_equal=True,
                     per_shard_loss_bitwise_equal=True,restored_after_every_update=True)
    model,_=cg.load_source_graph(42,80)
    before=model.dense_mean.clone()
    roster,_=adapt.fit_roster()
    k=next(k for k,ids in roster.items() if len(ids)>=4)
    log=adapt.finetune(model,{k:roster[k][:4]},train.vectors("val"),
                       SimpleNamespace(device="cpu",microbatch=2),smoke=True,converter_for=cg.converter_for)
    assert log["epochs"][0]["steps"]==2 and torch.equal(before,model.dense_mean) and len(before)==97
    proof["protected_adapter_cpu_steps"]=2
    proof["dense_columns_preserved"]=len(before)
    ev.write_report(pair.HERE/"continuation-smoke.json",proof)
    print(proof,flush=True)


if __name__=="__main__":
    main()
