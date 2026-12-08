"""Checkpoint the released trainer between complete optimizer updates on a single GPU."""
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import resource
import shutil
from tempfile import TemporaryDirectory
from time import monotonic, process_time
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.features.trajectory_encoder import train
from .storage import digest as file_hash, load_verified_tensor, save_tensor


NATIVE_SHA = "98139cb62b768820644b1989be5ebac9c224eaa4b175760e45fd0fd12e14fc59"
SPARSE_PREFIXES = ("id_emb.", "id_bias.")


class Snapshots:
    def __init__(self, folder, identity, update, request, profile=False, fallback=None):
        self.folder = Path(folder)
        self.identity = identity
        self.update = update
        self.request = request
        self.last = monotonic()
        self.retry_after = 0
        self.current = self.folder / "current.json"
        self.fallback = fallback
        self.profile=profile
        self.started_steps=0
        self.profile_request=self.request.with_name("profile-request")
        self.reload_request=self.request.with_name("reload-request")
        self.trace=None

    def readable(self):
        return self.current if self.current.is_file() or self.fallback is None else self.fallback

    def begin(self,step,device):
        self.started_steps+=1
        if not self.profile or (self.started_steps not in (1,4) and not self.profile_request.is_file()):
            return
        self.profile_request.unlink(missing_ok=True)
        self.device=device
        if device.type=="cuda":
            torch.cuda.synchronize(device)
        self.trace=dict(step=step,stages={})
        self.clock=(monotonic(),process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_majflt)

    def section(self,name):
        if self.trace is None:
            return
        if self.device.type=="cuda":
            torch.cuda.synchronize(self.device)
        now=(monotonic(),process_time(),resource.getrusage(resource.RUSAGE_SELF).ru_majflt)
        wall,cpu,faults=[a-b for a,b in zip(now,self.clock,strict=True)]
        self.trace["stages"][name]=dict(seconds=round(wall,4),cpu_seconds=round(cpu,4),major_faults=faults)
        self.clock=now

    def restore(self, model, dense, sparse, device, total):
        params = {k:p for k,p in model.named_parameters() if k.startswith(SPARSE_PREFIXES)}
        self.visited = {k:np.zeros(len(p),np.bool_) for k,p in params.items()}
        pointer=self.readable()
        if pointer is None or not pointer.is_file():
            return 0
        record = json.loads(pointer.read_text())
        step = record["step"]
        if record["identity"] != self.identity or not 0 < step <= total or set(record["sparse"]) != set(params):
            raise ValueError("Incompatible encoder checkpoint")
        directory = pointer.parent/f"step-{step}"
        def load(name):
            return load_verified_tensor(directory/name,record["sha256"][name])
        saved = load("dense.pt")
        missing, unexpected = model.load_state_dict(saved["model"],strict=False)
        if set(missing) != set(params) or unexpected:
            raise ValueError("Checkpoint dense parameters differ from this encoder")
        dense.load_state_dict(saved["optimizer"])
        for group,options in zip(sparse.param_groups,saved["sparse_groups"],strict=True):
            group.update(options)
        with torch.no_grad():
            for name,p in params.items():
                state = sparse.state[p]
                meta = record["sparse"][name]
                state["step"] = meta["updates"]
                for i,file in enumerate(meta["chunks"],start=1):
                    block = load(file)
                    rows = block["row"]
                    self.visited[name][rows.numpy()] = True
                    p.index_copy_(0,rows,block["weight"])
                    storage = sparse.stored_rows(p,rows,create=True) if hasattr(sparse,"stored_rows") else rows
                    for field in ("exp_avg","exp_avg_sq"):
                        state[field].index_copy_(0,storage,block[field])
                    if len(meta["chunks"])>=32 and (i%32==0 or i==len(meta["chunks"])):
                        print(f"Checkpoint step {step}: verified and restored {i}/{len(meta['chunks'])} blocks of {name}",flush=True)
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"],device)
        self.last = monotonic()
        return step

    def finish_profile(self, step, device):
        self.section("sparse_optimizer")
        if self.trace is not None:
            if device.type=="cuda":
                self.trace.update(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device),
                                  free_bytes=torch.cuda.mem_get_info(device)[0])
            proof=self.request.with_name(f"profile-step-{step}.json")
            proof.write_text(json.dumps(self.trace,indent=2)+"\n")
            result=self.trace
            self.trace=None
            return result

    def after_step(self, step, model, dense, sparse, device, total):
        self.finish_profile(step,device)
        params = {k:p for k,p in model.named_parameters() if k.startswith(SPARSE_PREFIXES)}
        for name,p in params.items():
            if p.grad is not None:
                self.visited[name][p.grad._indices()[0].numpy()] = True
        self.update(step,total)
        reload_now=self.reload_request.is_file()
        if monotonic()>=self.retry_after and (step in (1,20) or monotonic()-self.last >= 3600 or self.request.exists() or reload_now):
            try:
                self.save(step,model,dense,sparse,device,params)
            except (OSError,RuntimeError) as exc:
                if isinstance(exc,RuntimeError) and not any(k in str(exc) for k in ("iostream","unexpected pos","failed writing")):
                    raise
                issue=dict(step=step,error=str(exc))
                self.request.with_name("checkpoint-write-error.json").write_text(json.dumps(issue)+"\n")
                self.request.touch()
                self.retry_after=monotonic()+120
                print("Checkpoint write will be retried",issue,flush=True)
                return
            self.request.unlink(missing_ok=True)
            self.request.with_name("checkpoint-write-error.json").unlink(missing_ok=True)
            self.last = monotonic()
            if reload_now and step<total:
                self.reload_request.unlink()
                raise SystemExit(75)

    def save(self, step, model, dense, sparse, device, params):
        self.folder.mkdir(parents=True,exist_ok=True)
        previous = json.loads(self.current.read_text())["step"] if self.current.exists() else None
        if previous == step:
            return
        record = dict(step=step,identity=self.identity,sha256={},sparse={})
        # Each generation is self-contained. Unvisited IDs retain their native seeded initialization.
        with TemporaryDirectory(dir=self.folder,prefix=".writing-") as tmp:
            directory = Path(tmp)/"generation"
            directory.mkdir()
            def put(name,value):
                file = directory/name
                verified = save_tensor(value,file,self.request.parent/"checkpoint-staging")
                record["sha256"][name] = verified or file_hash(file)
            saved = dict(model={k:v for k,v in model.state_dict().items() if k not in params},
                         optimizer=dense.state_dict(),cpu_rng=torch.get_rng_state(),
                         sparse_groups=[{k:v for k,v in group.items() if k!="params"} for group in sparse.param_groups])
            if device.type == "cuda":
                saved["cuda_rng"] = torch.cuda.get_rng_state(device)
            put("dense.pt",saved)
            for name,p in params.items():
                rows = np.flatnonzero(self.visited[name])
                state = sparse.state[p]
                meta = dict(updates=int(state["step"]),chunks=[])
                row_bytes=8+3*p[0].numel()*p.element_size()
                rows_per_file=max(1,(128<<20)//row_bytes)
                for offset in range(0,len(rows),rows_per_file):
                    ids = torch.from_numpy(rows[offset:offset+rows_per_file].copy())
                    storage = sparse.stored_rows(p,ids) if hasattr(sparse,"stored_rows") else ids
                    filename = f"{name}-{offset}.pt"
                    put(filename,dict(row=ids,weight=p.detach().index_select(0,ids),
                        exp_avg=state["exp_avg"].index_select(0,storage),exp_avg_sq=state["exp_avg_sq"].index_select(0,storage)))
                    meta["chunks"].append(filename)
                record["sparse"][name] = meta
            # Publish all tensor files before switching the atomic pointer.
            target = self.folder/f"step-{step}"
            if target.exists() and previous != step:
                self.remove_generation(step)
            directory.rename(target)
            pending = self.current.with_suffix(".pending")
            pending.write_text(json.dumps(record)+"\n")
            pending.replace(self.current)
        if previous is not None and previous != step:
            self.remove_generation(previous)

    def remove_generation(self, step):
        directory = (self.folder/f"step-{int(step)}").resolve()
        if directory.parent != self.folder.resolve() or directory.name != f"step-{int(step)}":
            raise ValueError("Invalid encoder checkpoint location")
        shutil.rmtree(directory)

    def retire(self):
        """Release rolling optimizer storage after publication of the verified final model."""
        if self.current.is_file():
            record=json.loads(self.current.read_text())
            if record["identity"]!=self.identity:
                raise ValueError("Unexpected identity in completed encoder's optimizer storage")
            self.current.rename(self.current.with_name("retired.json"))
            self.remove_generation(record["step"])


@contextmanager
def resumable(snapshots):
    """Keep the training and random draws in upstream _fit; insert checkpoint and batch-cursor hooks."""
    source_file = Path(inspect.getfile(train._fit))
    if file_hash(source_file) != NATIVE_SHA:
        raise ValueError("The pinned encoder training loop changed")
    source = inspect.getsource(train._fit)
    edits = {
        "    step, epoch = 0, 0": """    step = snapshots.restore(model,opt,opt_id,device,total)
    epoch, cursor = divmod(step,len(epoch_batches))
    for _ in range(1,epoch):
        data.batches(cfg["token_budget"],rng,oversampling)""",
        "        for batch in epoch_batches:": "        for batch in epoch_batches[cursor:]:",
        "            sequences = torch.from_numpy(batch).to(device)": '            snapshots.begin(step+1,device)\n            sequences = torch.from_numpy(batch).to(device)',
        '                rep = items.rep(model, torch.where(mask, data.item[idx], 0), valid=mask, id_drop=id_drop)': '                batch_items = torch.where(mask, data.item[idx], 0)\n                snapshots.section("history_batch_gather")\n                rep = items.rep(model, batch_items, valid=mask, id_drop=id_drop)',
        "                h = model.encode(rep, data.et[idx].long() * mask, data.es[idx].long() * mask)": '                snapshots.section("history_lookup_and_item_tower")\n                h = model.encode(rep, data.et[idx].long() * mask, data.es[idx].long() * mask)',
        "            scale = model.logit_scale.exp().clamp(max=100.0)": '            snapshots.section("history_transformer")\n            scale = model.logit_scale.exp().clamp(max=100.0)',
        '            loss = 1.0 * head_loss("fe", fe_states, fe_positives, pool, scale, log_now)': '            snapshots.section("target_and_negative_sampling")\n            loss = 1.0 * head_loss("fe", fe_states, fe_positives, pool, scale, log_now)\n            snapshots.section("feed_open_loss")',
        "            opt.zero_grad(set_to_none=True)": '            snapshots.section("new_item_loss")\n            opt.zero_grad(set_to_none=True)',
        "            loss.backward()": '            loss.backward()\n            snapshots.section("backward")',
        "            opt_id.step()": '            snapshots.section("dense_optimizer")\n            opt_id.step()',
        "            step += 1": "            step += 1\n            snapshots.after_step(step,model,opt,opt_id,device,total)",
        "        epoch += 1": "        cursor = 0\n        epoch += 1",
    }
    for anchor,replacement in edits.items():
        if source.count(anchor)!=1:
            raise ValueError(f"Checkpoint insertion point has changed: {anchor}")
        source = source.replace(anchor,replacement)
    namespace = dict(vars(train),snapshots=snapshots)
    exec(compile(source,str(source_file),"exec"),namespace)
    with patch.object(train,"_fit",namespace["_fit"]):
        yield
