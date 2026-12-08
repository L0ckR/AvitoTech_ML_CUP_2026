"""Compare interrupted and uninterrupted archived teachers on official candidate rows."""
import copy
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model.config import load_recipe
from avito_ranker.training.train import read_exploration_probability

from .kaggle_legacy_seeds import FeedMetadata,compiled,cpu_source,family,schedule,tensor_sha
from .kaggle_ranker_check import actual_feeds,compact_native,exact_tree
from .kaggle_ranker_runtime import block_entries,configure,mounted
from .legacy import bind_split,legacy_column,recorded_args,training_arguments
from .legacy_resume import ArchivedSnapshots,continued_main
from .ranker_blocks import make_view
from .ranker_pack import key
from .ranker_resume import EndSegment
from .storage import digest


def run_member(source,trainer,record,work,mini,table,probability,view,device,resume,parent):
    work.mkdir(parents=True)
    tree=work/"<repo>"
    proba=tree/"eda/labels_position/out/train_prandom.npz"
    proba.parent.mkdir(parents=True)
    np.savez(proba,fidx=np.arange(len(table)),p_random=probability)
    if parent is not None:
        init_link=tree/"nn/ckpt"/parent.name
        init_link.parent.mkdir(parents=True)
        init_link.symlink_to(parent)
    with family(source,trainer,work) as module:
        # Isolate optimizer restoration from parallel CPU floating-point reductions in this comparison.
        if device.type=="cpu":
            torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        class Sample(module.SplitData):
            def __init__(self,split,_dev,**kwargs):
                bind_split(self,mini,table)
                self.split=split
                self.xt=None

            def attach_xt(self,names):
                if [key(legacy_column(n)) for n in names]!=[key(c) for c in view.columns]:
                    raise ValueError("Different features in the bounded archive test")
                self.xt=mini.inputs

        args=dict(record["args"])
        args.update(epochs=.7,holdout=2,cand_budget=512,max_feeds=4,eval_every=2,
                    warmup=1,cooldown_frac=1.,cooldown_mix=1.,save_steps="2")
        if parent:
            prefix,step=parent.stem.split("@")
            args["init"]="<repo>/nn/ckpt/"+parent.name
        argv=recorded_args(module,args)
        if parent:
            argv=training_arguments(argv,dict(initializer=prefix,initializer_step=int(step)),tree)
        eligible={c.file for c in view.columns}
        base=cpu_source(module) if device.type=="cpu" else inspect.getsource(module.main)
        metrics={}
        def observe(model,opts,mix_rng,expl_i):
            metrics.update(last_model=tensor_sha(model.state_dict()),optimizers=copy.deepcopy([o.state_dict() for o in opts]),
                           cpu_rng=torch.get_rng_state(),numpy_rng=np.random.get_state()[1].copy(),
                           mix_rng=copy.deepcopy(mix_rng.bit_generator.state),exploration_batches=expl_i)
            if device.type=="cuda":
                metrics["cuda_rng"]=torch.cuda.get_rng_state(device)
        boundary="    train_min = (time.time() - t0) / 60"
        # Keep the end-of-loop marker consumed by the production resume hook before this read-only observer.
        base=base.replace(boundary,boundary+"\n    observe(model,opts,mix_rng,expl_i)")
        runtime=dict(SplitData=Sample,feat_exists=lambda sp,n:n in eligible,observe=observe,
                     Logger=lambda *_:lambda *_args:None)
        with patch.object(sys,"argv",[str(source/trainer),*argv]):
            metadata=FeedMetadata(table,view)
            metadata.batches=module.SplitData.batches.__get__(metadata)
            plan=schedule(module,metadata,base)
            if plan["steps"]<=4:
                raise ValueError("Too few bounded steps to test evaluation and resume")
            ident=dict(member=args["variant"],steps=plan["steps"],target_step=plan["steps"],plan_sha256=plan["plan_sha256"])
            if not resume:
                compiled(module,base,**runtime)()
            else:
                previous=None
                for i,limit in enumerate((1,2,None)):
                    dest=work/f"segment-{i+1}"
                    snapshot=ArchivedSnapshots(dest,ident,previous,stop_after=limit)
                    try:
                        continued_main(module,snapshot,source=base,**runtime)()
                    except EndSegment:
                        if limit is None:
                            raise
                        previous=dest/"fdx-legacy-progress.json"
                        if json.loads(previous.read_text())["step"]!=(1,3)[i]:
                            raise ValueError("The bounded update was interrupted at the wrong step")
                    else:
                        if limit is not None:
                            raise ValueError("The archived optimizer did not pause")
            name=args["variant"]
            log=json.loads((module.LOGS/(name+".json")).read_text())
            metrics.update(history=[{k:v for k,v in row.items() if k!="minutes"} for row in log["history"]],
                           kept_step=log["best_step"],val_ndcg=log["val_ndcg"],steps=plan["steps"])
            kept=torch.load(module.CKPT/(name+".pt"),map_location="cpu",weights_only=True)
            metrics["kept_weights"]=tensor_sha(kept["state_dict"])
            for split in ("val","test"):
                metrics[split]=np.load(module.PREDS/f"nn_{name}_trainonly_{split}.npy")
            return metrics,(module.CKPT/(name+"@2.pt")).resolve()


def replay(source,entries,output,device):
    device=torch.device(device)
    table=read_feeds("train")
    block=json.loads(Path(entries[0]["manifest"]).read_text())
    view=load_recipe("full").view
    validated=make_view("train",entries,view.columns,"cpu",complete=False)
    matrix=validated.blocks[0][2]
    probability=read_exploration_probability(table["M"].to_numpy())
    ids=actual_feeds(table,probability,block["end_feed"])
    mini,candidates=compact_native(view,ids,matrix,device)
    # Use the local candidate offsets from the compact split when evaluating held-out feeds.
    import polars as pl
    small=table[ids].with_columns(pl.Series("cand_off",mini.candidate_offsets))
    roster=json.loads((source/"teacher-lineage.json").read_text()) if (source/"teacher-lineage.json").is_file() else json.loads(
        Path(__file__).with_name("teacher-student-lineage.json").read_text())
    records={**roster["plateau_initializers"],**roster["teachers"]}
    proof={}
    parents={}
    with TemporaryDirectory() as temp:
        scratch=Path(temp)
        for name in ("v17_pre2s_s101","v23_gru_pre2s_s501","r6_cd_m02_r101"):
            info=records[name]
            path=source/info["path"]
            if digest(path)!=info["sha256"]:
                raise ValueError("The published arguments changed")
            record=json.loads(path.read_text())
            results=[]
            for mode in ("continuous","resumed"):
                initializer=parents.get(mode) if "initializer" in info else None
                stats,snapshot=run_member(source,info["trainer"],record,scratch/(name+"-"+mode),
                    mini,small,probability[ids],view,device,mode=="resumed",initializer)
                if name=="v17_pre2s_s101":
                    parents[mode]=snapshot
                results.append(stats)
            a,b=results
            opt_tensors=exact_tree(a.pop("optimizers"),b.pop("optimizers"))
            for item in ("val","test","numpy_rng"):
                np.testing.assert_array_equal(a.pop(item).view(np.uint32),b.pop(item).view(np.uint32))
            for item in ("cpu_rng","cuda_rng"):
                if item in a:
                    torch.testing.assert_close(a.pop(item),b.pop(item),rtol=0,atol=0)
            if a!=b or a["exploration_batches"]<1:
                raise ValueError(f"Selection, final weights or exploration differed for {name}")
            proof[name]=dict(steps=a["steps"],kept_step=a["kept_step"],optimizer_tensors=opt_tensors,
                evaluated_steps=[r["step"] for r in a["history"]],saved_after=[1,3],warm_start=initializer is not None,
                validation_and_test_bit_equal=True,optimizer_states_equal=True,model_weights_equal=True,
                torch_and_numpy_rng_equal=True,exploration_order_equal=True)
    output.mkdir(parents=True,exist_ok=True)
    result=dict(feeds=len(ids),candidates=len(candidates),device=str(device),torch=str(torch.__version__),
                sample="bounded replay on genuine pre-window candidate rows",early_matrix_sha256=block["sha256"],models=proof)
    (output/"fdx-legacy-check.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


def main():
    source=Path(os.environ["FDX_SOURCE"])
    parents=mounted(Path("/kaggle/input"),json.loads(os.environ["FDX_RANKER_PARENTS"]))
    with TemporaryDirectory() as tmp:
        configure(source,parents,Path(tmp),("train",))
        replay(source,block_entries(parents,"train",prefix_only=True),Path("/kaggle/working"),"cpu")


def compare_replays(hosted,local_cpu,local_cuda):
    files={"kaggle_cpu":hosted,"local_cpu":local_cpu,"local_cuda":local_cuda}
    evidence={k:json.loads(file.read_text()) for k,file in files.items()}
    shared=("models","feeds","candidates","early_matrix_sha256")
    ref=evidence["kaggle_cpu"]
    if (ref["device"]!="cpu" or evidence["local_cpu"]["device"]!="cpu" or
            not evidence["local_cuda"]["device"].startswith("cuda") or
            set(ref["models"])!={"v17_pre2s_s101","v23_gru_pre2s_s501","r6_cd_m02_r101"}):
        raise ValueError("Incomplete archived training controls")
    result={}
    for runtime,info in evidence.items():
        if any(info[k]!=ref[k] for k in shared[1:]) or info["models"].keys()!=ref["models"].keys():
            raise ValueError("The replay runs used different candidate rows or model families")
        for member,checked in info["models"].items():
            fields={k:v for k,v in checked.items() if k!="kept_step"}
            if (fields!={k:v for k,v in ref["models"][member].items() if k!="kept_step"} or
                    checked["steps"]!=11 or checked["saved_after"]!=[1,3] or
                    checked["warm_start"]!=(member=="r6_cd_m02_r101") or
                    not all(checked[k] is True for k in ("validation_and_test_bit_equal","model_weights_equal",
                            "optimizer_states_equal","torch_and_numpy_rng_equal","exploration_order_equal"))):
                raise ValueError(f"Different continuation result for {member}/{runtime}")
            item=result.setdefault(member,{**fields,"selected_steps":{}})
            item["selected_steps"][runtime]=checked["kept_step"]
    return dict(feeds=ref["feeds"],candidate_rows=ref["candidates"],early_matrix_sha256=ref["early_matrix_sha256"],
                sample=ref["sample"],diagnostic_determinism=True,models=result,hosted_manifest_sha256=digest(hosted),
                local_cpu_sha256=digest(local_cpu),local_cuda_sha256=digest(local_cuda))


if __name__=="__main__":
    main()
