"""Train and score the published two-head causal encoder on compact, source-only item coordinates."""
import argparse
import fcntl
import hashlib
import json
import math
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import polars as pl
import torch
from avito_ranker.data import flatten
from avito_ranker.features.trajectory_encoder import score as upstream_score
from avito_ranker.features.trajectory_encoder import train as upstream
from avito_ranker.features.trajectory_encoder.tables import ItemTables
from neural_prepare import write_json

from ..full_graph import pool
from ..full_graph.train import atomic_save
from .causal_corpus import ROOT

SEED = 6061
MODEL = dict(d=192,layers=3,heads=4,dropout=.05)
VARIANT = dict(d_id=32,id_bias=False)
NEG = dict(negatives_feed_open=384,negatives_new_item=128,negatives_uniform=512)
MILESTONES = (128,512,2048)


def array(root,name):
    return np.load(root/(name+".npy"),mmap_mode="r")


class CompactCorpus(upstream.CorpusOnGpu):
    def __init__(self, root, device):
        def tensor(name):
            return torch.tensor(array(root,name),device=device)
        self.off_np = array(root,"seq_off")
        self.lens_np = np.diff(self.off_np)
        self.off = tensor("seq_off")
        self.lens = torch.tensor(self.lens_np,device=device)
        self.item,self.et,self.es = [tensor(n) for n in ("tok_item","tok_et","tok_es")]
        self.tgt = {"new":tensor("tgt_new")}
        self.feed_opens = tensor("tgt_fe_multi")
        bos = upstream._start_targets(self.off_np,*[array(root,n) for n in ("tok_item","tok_et","tok_es")])
        self.start_tgt = {n:torch.tensor(v,device=device) for n,v in zip(upstream.HEADS,bos,strict=True)}
        self.sequence_split = array(root,"seq_split")
        self.exclude_test = False


class LocalItems(ItemTables):
    def __init__(self, bank, emb, cat, slots, device, host_content=False):
        self.n_items = len(emb)
        self.tab = torch.empty((len(emb),128),device="cpu" if host_content else device,dtype=torch.int8)
        for lo in range(0,len(emb),250000):
            ix = emb[lo:lo+250000]
            self.tab[lo:lo+len(ix)] = torch.from_numpy(np.asarray(bank[np.maximum(ix,0)])).to(self.tab.device)
        self.has = torch.tensor(emb>=0,device=device)
        self.cat = torch.tensor(cat,device=device)
        self.slot = torch.tensor(slots,device=device)

    def rep(self, model, items, valid=None, id_drop=0.):
        if self.tab.device == items.device:
            return super().rep(model,items,valid=valid,id_drop=id_drop)
        it = items.long().clamp_min(0)
        has = self.has[it]
        if valid is not None:
            has = has & valid
        vectors = self.tab[it.cpu()].to(items.device)
        return model.item_rep(vectors,has,self.cat[it].long(),self.slot[it].long(),id_drop)


def trajectory_batch(data, ids, device, host_data):
    sequences = torch.as_tensor(ids,device=data.off.device)
    index, mask, longest = upstream.padded_index(data.off,data.lens,sequences)
    if not host_data:
        return data, sequences, index, mask, longest
    # Every subsequent lookup in the reference trainer is restricted to these rows.
    # Copy each ordered field once, including padding, and preserve the original item IDs.
    flat = index.flatten()
    batch = SimpleNamespace(item=data.item[flat].to(device), et=data.et[flat].to(device), es=data.es[flat].to(device),
                            feed_opens=data.feed_opens[flat].to(device), tgt={"new":data.tgt["new"][flat].to(device)},
                            start_tgt={key:values[sequences].to(device) for key,values in data.start_tgt.items()})
    local = torch.arange(index.numel(),device=device).reshape(index.shape)
    return batch, torch.arange(len(ids),device=device), local, mask.to(device), longest


def id_index(root):
    keys = array(root,"keys")
    known = array(root,"item_count") >= 3
    slots = np.zeros(len(known),"i4")
    slots[known] = np.arange(1,known.sum()+1,dtype="i4")
    return keys,slots


def verify(root):
    info = json.loads((root/"complete.json").read_text())
    for name,sha in info["hashes"].items():
        if pool.digest(root/(name+".npy")) != sha:
            raise ValueError("Encoder corpus differs from its recorded inputs")
    return info


def train(args):
    info = verify(args.root)
    keys,slots = id_index(args.root)
    items = LocalItems(flatten.read_item_embeddings("train"),array(args.root,"emb_idx"),
                       array(args.root,"item_cat"),slots,args.device,host_content=args.host_data)
    items.corpus_items = torch.arange(len(keys),device=args.device,dtype=torch.int32)
    items.count_fe,items.count_new = [array(args.root,k) for k in ("count_fe","count_new")]
    items.set_sampling_correction(*NEG.values())
    items.logq = items.logq.to(args.device)
    data = CompactCorpus(args.root,"cpu" if args.host_data else args.device)
    torch.manual_seed(SEED)
    model = upstream.build_model(info["learned_id_items"],MODEL,VARIANT).to(args.device)
    dense = [v for k,v in model.named_parameters() if not k.startswith("id_emb.")]
    opt = torch.optim.AdamW(dense,lr=.001,weight_decay=.01,fused=args.device=="cuda")
    sparse = torch.optim.SparseAdam(model.id_emb.parameters(),lr=.01)
    plans = [data.batches(4096,np.random.default_rng(SEED+i),1) for i in range(2)]
    steps = [ids for epoch in plans for ids in epoch]
    cfg = dict(corpus_sha=pool.digest(args.root/"complete.json"),seed=SEED,model=MODEL,variant=VARIANT,
               max_positions_per_head=1536,token_budget=4096,negatives=NEG,epochs=2,total_steps=len(steps),
               new_item_weight=.5,id_dropout=.3,peak_lr=.001,id_peak_lr=.01,warmup=150,
               sampled_loss_sha=pool.digest(Path(upstream.__file__)),device=args.device)
    if args.host_data:
        cfg["host_data"] = True
    resume = args.run/"resume.pt"
    done,tokens = 0,0
    if resume.exists():
        state = torch.load(resume,map_location="cpu",weights_only=True)
        if state["recipe"] != cfg:
            raise ValueError("Encoder training recipe changed")
        done,tokens = state["steps"],state["events"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["dense_opt"])
        sparse.load_state_dict(state["sparse_opt"])
        del state
    else:
        write_json(args.run/"recipe.json",cfg)
    stop = min(args.stop,len(steps))
    last_loss=None
    for j in range(done,stop):
        ids=steps[j]
        torch.manual_seed(SEED*10000+j)
        rate=min(1.,(j+1)/cfg["warmup"])*(.1+.9*(1+math.cos(math.pi*j/len(steps)))/2)
        opt.param_groups[0]["lr"],sparse.param_groups[0]["lr"] = .001*rate,.01*rate
        batch,sequences,idx,mask,length = trajectory_batch(data,ids,args.device,args.host_data)
        with torch.autocast(args.device,dtype=torch.bfloat16):
            rep=items.rep(model,batch.item[idx],valid=mask,id_drop=.3)
            states=model.encode(rep,batch.et[idx].long()*mask,batch.es[idx].long()*mask)
        scale=model.logit_scale.exp().clamp(max=100.)
        fe,positive=upstream._head_targets("fe",batch,idx,mask,sequences,states,length,1536)
        new=batch.tgt["new"][idx][mask & (batch.tgt["new"][idx]>=0)]
        negative=upstream._negative_pool(positive,new,items,NEG)
        other,novel=upstream._head_targets("new",batch,idx,mask,sequences,states,length,1536)
        loss=states.sum()*0
        for head,x,y,weight in (("fe",fe,positive,1.),("new",other,novel,.5)):
            if len(y):
                query=model.query(x.float(),head)
                with torch.autocast(args.device,dtype=torch.bfloat16):
                    value,_=upstream.sampled_softmax(model,items,query,y,negative,scale,.3)
                loss=loss+weight*value
        opt.zero_grad(set_to_none=True)
        sparse.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dense,1.,error_if_nonfinite=True)
        opt.step()
        sparse.step()
        tokens+=int(data.lens_np[ids].sum())
        step=j+1
        if step%args.save_every==0 or step==stop:
            last_loss=float(loss.detach())
            atomic_save(resume,dict(recipe=cfg,steps=step,events=tokens,model=model.state_dict(),
                                    dense_opt=opt.state_dict(),sparse_opt=sparse.state_dict()))
            write_json(args.run/"progress.json",dict(step=step,events=tokens,total_steps=len(steps),last_loss=last_loss))
            print(step,tokens,last_loss,flush=True)
        if step in MILESTONES or step==len(steps) or step==stop:
            atomic_save(args.run/f"model-{step}.pt",dict(recipe=cfg,step=step,events=tokens,model=model.state_dict()))


def score_group(model, device, keys, slots, start_query, bank, fields, layout, feed_ids, roster):
    co,m,ho,h=layout
    frames=[]
    for lo in range(0,len(roster),48):
        take=roster[lo:lo+48]
        hr=np.repeat(ho[take]+h[take]-1+flatten.feed_offsets(h[take]),h[take])-np.arange(h[take].sum())
        cr=flatten.rows_of_feeds(co[take],m[take])
        def get_both(field):
            return np.r_[fields["hist_"+field][hr],fields["cand_"+field][cr]]
        observed=np.column_stack([get_both(k) for k in ("item_id","category_id","emb_idx")])
        distinct,inv=np.unique(observed,axis=0,return_inverse=True)
        ids,category,content=distinct.T
        row=np.searchsorted(keys,ids).clip(0,len(keys)-1)
        slot=np.where(keys[row]==ids,slots[row],0).astype("i4")
        item=LocalItems(bank,content,category,slot,device)
        hist=dict(item_id=inv[:len(hr)].astype("i4"),event_type=fields["hist_event_type"][hr],
                  event_source=fields["hist_event_source"][hr])
        if not len(hr):
            hist={k:np.zeros(1,v.dtype) for k,v in hist.items()}
        chunk=upstream_score.FeedChunk(device,h[take],hist,m[take],inv[len(hr):].astype("i4"))
        values=upstream_score.score_chunk(model,item,chunk)
        model.eval()
        with torch.autocast(device,dtype=torch.bfloat16):
            rep=item.rep(model,chunk.c_item)
        vec=model.out_vec(rep.float())
        scale=model.logit_scale.exp().clamp(max=100.)
        no_history=(scale*(vec*start_query).sum(-1)+model.bias(item.slot[chunk.c_item.long()])).cpu().numpy()
        values["start_query"]=no_history
        if np.any(h[take]==0):
            absent=np.repeat(h[take]==0,m[take])
            # Different padded tensor shapes may choose different bfloat16 kernels.
            np.testing.assert_allclose(no_history[absent],values["fe"][absent],atol=.04,rtol=.005)
        frames.append(pl.DataFrame(dict(feed_id=np.repeat(feed_ids[take],m[take]),
                      item_id=fields["cand_item_id"][cr],**values)))
    frame=pl.concat(frames)
    if len(frame)!=m[roster].sum() or not frame.select(pl.all_horizontal(
                pl.col(list(values)).is_finite()).all()).item() or frame.unique(["feed_id","item_id"]).height!=len(frame):
        raise ValueError("Incomplete trajectory scores")
    return frame


def source_blocks(times, before_day, count):
    from ..reference_inputs.blocks import BLOCK, order
    if np.any(times[1:]<times[:-1]):
        raise ValueError("Source feeds must be chronological")
    plan = [int(p) for p in order(len(times),"train") if flatten.moscow_day(times[p*BLOCK])>=before_day]
    if not 0<count<=len(plan):
        raise ValueError(f"Choose between 1 and {len(plan)} complete source blocks")
    return [(p,np.arange(p*BLOCK,min(len(times),(p+1)*BLOCK))) for p in plan[:count]]


@torch.inference_mode()
def score(args):
    keys,slots=id_index(args.root)
    ckpt=args.run/f"model-{args.step}.pt"
    saved=torch.load(ckpt,map_location="cpu",weights_only=True)
    corpus=args.root/"complete.json"
    if saved["recipe"]["corpus_sha"]!=pool.digest(corpus):
        raise ValueError("Unrecognized encoder corpus")
    model=upstream.build_model(int(slots.max()),MODEL,VARIANT).to(args.device)
    model.load_state_dict(saved["model"])
    model.eval()
    empty=torch.empty((1,0),device=args.device,dtype=torch.long)
    with torch.autocast(args.device,dtype=torch.bfloat16):
        start=model.encode(torch.empty((1,0,model.d),device=args.device),empty,empty)
    start_query=model.query(start[:,0].float(),"fe")
    split=args.split
    src=flatten.read_feeds(split)
    layout=flatten.feed_layout(src)
    bank=flatten.read_item_embeddings(split)
    fields={k:flatten.read_flat(split,k) for k in ("cand_item_id","cand_category_id","cand_emb_idx",
            "hist_item_id","hist_category_id","hist_emb_idx","hist_event_type","hist_event_source")}
    root=args.run/f"step-{args.step}"
    recipe=json.loads(corpus.read_text())
    feed_ids,times=[src[k].to_numpy() for k in ("feed_id","timestamp")]
    if split=="train":
        if "before_moscow_day" not in recipe or not args.train_blocks:
            raise ValueError("Source scores require a time-censored encoder and a positive block count")
        groups=source_blocks(times,recipe["before_moscow_day"],args.train_blocks)
    else:
        groups=[(None,np.arange(len(src)))]
    model_sha=pool.digest(ckpt)
    for block,roster in groups:
        dest=root/(split+".parquet") if block is None else root/"train"/f"{block:04d}.parquet"
        proof=dict(model_sha256=model_sha,rows=int(layout[1][roster].sum()),feeds=len(roster),step=args.step,
                   events_seen=saved["events"])
        if "before_moscow_day" in recipe:
            proof.update(inference_device=args.device,inference_dtype="bfloat16",corpus_sha=saved["recipe"]["corpus_sha"])
        if block is not None:
            earliest=int(times[roster].min())
            if earliest<=recipe["last_timestamp"]:
                raise ValueError("A train forecast predates the latest encoder snapshot")
            proof.update(block=block,earliest_timestamp=earliest,latest_encoder_snapshot=recipe["last_timestamp"],
                         corpus_sha=saved["recipe"]["corpus_sha"],feed_sha=hashlib.sha256(feed_ids[roster].tobytes()).hexdigest())
        receipt=dest.with_suffix(".json")
        if dest.exists() and receipt.exists():
            previous=json.loads(receipt.read_text())
            if all(previous.get(k)==v for k,v in proof.items()) and pool.digest(dest)==previous["prediction_sha256"]:
                continue
        frame=score_group(model,args.device,keys,slots,start_query,bank,fields,layout,feed_ids,roster)
        dest.parent.mkdir(exist_ok=True,parents=True)
        stage=dest.with_suffix(".partial")
        frame.write_parquet(stage)
        stage.replace(dest)
        proof["prediction_sha256"]=pool.digest(dest)
        write_json(receipt,proof)
        print(split,block,proof["feeds"],proof["rows"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["train","score"])
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--stop",type=int,default=2048)
    p.add_argument("--host-data",action="store_true",help="Stream each training batch from host RAM to the GPU")
    p.add_argument("--save-every",type=int,default=64,help="Updates between resumable optimizer snapshots")
    p.add_argument("--step",type=int,default=512)
    p.add_argument("--split",choices=["train","val","test"],default="val")
    p.add_argument("--train-blocks",type=int,help="Number of post-cutoff train blocks to score")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--cuda-memory-gib",type=float,default=3.5)
    args=p.parse_args()
    if args.save_every < 1:
        p.error("--save-every must be positive")
    if bool(args.train_blocks)!=(args.action=="score" and args.split=="train"):
        p.error("Use --train-blocks only when scoring train")
    args.run=args.root/"encoder192"
    args.run.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    if args.device=="cuda":
        torch.cuda.set_per_process_memory_fraction(min(1.,args.cuda_memory_gib*2**30/torch.cuda.get_device_properties(0).total_memory))
    with (args.run/(args.action+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (train if args.action=="train" else score)(args)
