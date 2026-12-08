"""Exercise native ranker batches and exact optimizer continuation on genuine pre-window train rows."""
from contextlib import ExitStack
from dataclasses import fields, replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import polars as pl
import torch
from avito_ranker.data import loader
from avito_ranker.data.flatten import feed_offsets, read_feeds, read_flat, read_item_embeddings, rows_of_feeds
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train
from .kaggle_ranker_runtime import block_entries, configure, mounted
from .ranker_blocks import BlockView, make_view
from .ranker_data import host_split
from .ranker_pack import columns, key
from .ranker_resume import EndSegment, RankerSnapshots, native_loop, teacher_schedules


def actual_feeds(table,probability,limit):
    rng=np.random.default_rng(20261123)
    hist=table["H"].to_numpy()[:limit]
    users=table["user_id"].to_numpy()[:limit]
    draws=[rng.choice(limit,20,replace=False),[0,limit-1]]
    for mask in (hist==0,hist>256,users==0,probability[:limit]>.9):
        pool=np.flatnonzero(mask)
        draws.append(rng.choice(pool,min(len(pool),5),replace=False))
    return np.unique(np.concatenate(draws)).astype(np.int64)


def compact_native(view,feed,matrix,device):
    table=read_feeds("train")[feed]
    sizes=table["M"].to_numpy().astype(np.int64)
    lengths=table["H"].to_numpy().astype(np.int64)
    candidate=rows_of_feeds(table["cand_off"].to_numpy(),sizes)
    # Native gather uses the first stored history row for padding even in an empty history.
    stored_lengths=np.maximum(1,lengths)
    history=rows_of_feeds(table["hist_off"].to_numpy(),stored_lengths)
    history=np.minimum(history,len(read_flat("train","hist_emb_idx"))-1)
    mini=table.with_columns(pl.Series("fidx",np.arange(len(feed),dtype=np.int32)),
        pl.Series("cand_off",feed_offsets(sizes)),pl.Series("hist_off",feed_offsets(stored_lengths)))
    embeddings={k:read_flat("train",k)[idx] for k,idx in (("cand_emb_idx",candidate),("hist_emb_idx",history))}
    item_rows=np.unique(np.concatenate([a[a>=0] for a in embeddings.values()]))
    item_table=np.ascontiguousarray(read_item_embeddings("train")[item_rows])
    def part(_split,name,**_kwargs):
        if name in embeddings:
            ids=embeddings[name]
            return np.where(ids<0,-1,np.searchsorted(item_rows,ids)).astype(ids.dtype)
        idx=feed if name=="user_emb" else history if name.startswith("hist_") else candidate
        return np.asarray(read_flat("train",name)[idx])
    mapping={key(c):i for i,c in enumerate(columns())}
    dense=np.ascontiguousarray(matrix[candidate][:,[mapping[key(c)] for c in view.columns]])
    with ExitStack() as stack:
        stack.enter_context(patch.object(loader,"read_feeds",return_value=mini))
        stack.enter_context(patch.object(loader,"read_flat",part))
        stack.enter_context(patch.object(loader,"read_item_embeddings",return_value=item_table))
        stack.enter_context(patch.object(loader,"_inputs_on_device",return_value=torch.from_numpy(dense).to(device)))
        result=loader.load_split("train",view,device)
    return result,candidate


def mini_run(split,recipe,seed,probability):
    torch.manual_seed(seed)
    domain=np.arange(split.n_feeds,dtype=np.int64)
    held=domain[-4:]
    fitting=domain[:-4]
    split.set_domain_mix(probability)
    rng=np.random.default_rng(seed)
    batches=split.plan_batches(fitting,512,4,shuffle=True,rng=rng)[:5]
    plan=train.RunPlan(probability,fitting,held,len(batches),batches)
    model=train.Ranker(recipe.model).to(split.device)
    model.set_dense_scaling(*train.dense_statistics(split,fitting,recipe.model.view))
    optimizers=train.build_optimizers(model,recipe.learning_rate,recipe.weight_decay)
    schedule=train.Schedule.from_fraction(len(batches),recipe.learning_rate,1,.6)
    pool=train.exploration_pool(fitting,probability)
    if not len(pool):
        raise ValueError("The native sample needs at least one exploration feed")
    explorer=train.ExplorationBatches(split,pool,1.,seed+1,512,4)
    holdout_rows=rows_of_feeds(split.candidate_offsets[held],split.feed_sizes[held])
    return train.Run(model,split,split,plan,holdout_rows,torch.from_numpy(probability).to(split.device),
                     optimizers,schedule,None,explorer)


def exact_tree(a,b):
    if isinstance(a,torch.Tensor):
        torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
        return 1
    if isinstance(a,dict):
        if a.keys()!=b.keys():
            raise ValueError("Different optimizer keys")
        return sum(exact_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return sum(exact_tree(x,y) for x,y in zip(a,b,strict=True))
    if a!=b:
        raise ValueError("Different optimizer or RNG setting")
    return 0


def check_training(split,recipe,probability,work):
    recipe=replace(recipe,eval_every=2,select_from_step=1)
    identity={"member":recipe.name+"-diagnostic","seed":951}
    first=mini_run(split,recipe,951,probability)
    baseline,pred,summary=train._run_steps(first,recipe,lambda _:None)
    rng=torch.get_rng_state().clone()
    gpu_rng=torch.cuda.get_rng_state(split.device).clone() if split.device.type=="cuda" else None
    previous=None
    for index,count in enumerate((1,2,None)):
        run=mini_run(split,recipe,951,probability)
        dest=work/(recipe.name+str(index))
        saver=RankerSnapshots(dest,identity,previous,stop_after=count)
        try:
            result=native_loop(saver)(run,recipe,lambda _:None)
        except EndSegment:
            if count is None:
                raise
            previous=dest/"fdx-ranker-progress.json"
            continue
        if count is not None:
            raise ValueError("The requested resume boundary was missed")
    trained,score,restored=result
    for k in ("kept_step","total_steps","val_ndcg","holdout_ndcg"):
        if summary[k]!=restored[k]:
            raise ValueError(f"Different native training or holdout selection at {k}")
    np.testing.assert_array_equal(pred.view(np.uint32),score.view(np.uint32))
    torch.testing.assert_close(rng,torch.get_rng_state(),rtol=0,atol=0)
    if gpu_rng is not None:
        torch.testing.assert_close(gpu_rng,torch.cuda.get_rng_state(split.device),rtol=0,atol=0)
    if first.explorer.used!=run.explorer.used or run.explorer.used<1:
        raise ValueError("The cooldown exploration decisions differ")
    model_tensors=exact_tree(baseline.state_dict(),trained.state_dict())
    optimizer_tensors=sum(exact_tree(a.state_dict(),b.state_dict()) for a,b in zip(first.optimizers,run.optimizers,strict=True))
    result=dict(steps=summary["total_steps"],saved_after=[1,3],kept_step=summary["kept_step"],
                model_tensors=model_tensors,optimizer_tensors=optimizer_tensors,exploration_batches=run.explorer.used,
                validation_predictions_bit_equal=True,cpu_rng_equal=True)
    if gpu_rng is not None:
        result["cuda_rng_equal"]=True
    return result


def replay(entries,output):
    torch.set_num_threads(2)
    output.mkdir(parents=True,exist_ok=True)
    table=read_feeds("train")
    record=json.loads(Path(entries[0]["manifest"]).read_text())
    matrix=np.load(entries[0]["matrix"],mmap_mode="r")
    probability=train.read_exploration_probability(table["M"].to_numpy())
    feed=actual_feeds(table,probability,record["end_feed"])
    identity=np.arange(len(feed),dtype=np.int64)
    native_rows={}
    with TemporaryDirectory() as tmp:
        for name in ("teacher_hard_label","teacher_hard_label_popularity_light"):
            recipe=train.TrainingRecipe.read(recipe_dir()/(name+".toml"))
            view=recipe.model.view
            packed=make_view("train",entries,view.columns,"cpu",complete=False)
            try:
                packed[torch.tensor([record["end_row"]])]
            except IndexError:
                pass
            else:
                raise ValueError("An unavailable learned feature was silently substituted")
            mini,candidates=compact_native(view,feed,matrix,"cpu")
            mini.set_domain_mix(probability[feed])
            host=host_split("train",InputView(()),"cpu",resident=False)
            host.view,host.inputs=view,packed
            host.set_domain_mix(probability)
            hash_input=hashlib.sha256()
            checked=set()
            for local in mini.plan_batches(identity,512,4):
                ref=mini.gather(local,with_positions=True)
                actual=host.gather(feed[local],with_positions=True)
                for col in fields(ref):
                    a,b=getattr(ref,col.name),getattr(actual,col.name)
                    if a is None:
                        if b is not None:
                            raise ValueError(col.name)
                        continue
                    if col.name=="feed_index":
                        a=torch.from_numpy(feed[a.cpu().numpy()])
                    if col.name=="candidate_row":
                        a=torch.from_numpy(candidates[a.cpu().numpy()])
                    torch.testing.assert_close(a,b,rtol=0,atol=0,equal_nan=True)
                    checked.add(col.name)
                hash_input.update(memoryview(actual.inputs.contiguous().numpy()).cast("B"))
            # Exercise a padded batch spanning multiple blocks and repeating rows, as in full training.
            pivot=int(candidates[len(candidates)//2])
            index=torch.tensor([[pivot-1,pivot,0],[pivot+2,record["end_row"]-1,pivot]],dtype=torch.int64)
            multi=BlockView(((0,pivot,matrix[:pivot]),(pivot,len(matrix),matrix[pivot:])),packed.positions,"cpu")
            torch.testing.assert_close(multi[index],packed[index],rtol=0,atol=0)
            del host
            result=check_training(mini,recipe,probability[feed],Path(tmp))
            native_rows[name]=dict(columns=view.n_inputs,batch_fields=sorted(checked),input_sha256=hash_input.hexdigest(),**result)
    proof=dict(sample="official pre-window train feeds; bounded continuation diagnostic",feeds=len(feed),
               candidates=len(candidates),empty_histories=int((table["H"].to_numpy()[feed]==0).sum()),
               early_matrix_sha256=record["sha256"],models=native_rows,native_schedules=teacher_schedules())
    (output/"fdx-ranker-check.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(f"Verified both ranker views and {len(proof['native_schedules'])} full published teacher schedules",flush=True)


def main():
    parents=mounted(Path("/kaggle/input"),json.loads(os.environ["FDX_RANKER_PARENTS"]))
    with TemporaryDirectory() as tmp:
        configure(Path(os.environ["FDX_SOURCE"]),parents,Path(tmp),("train",))
        replay(block_entries(parents,"train",prefix_only=True),Path("/kaggle/working"))


if __name__=="__main__":
    main()
