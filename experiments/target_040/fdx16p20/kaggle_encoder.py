"""Continue the published all_id64 run from a verified base and successive Kaggle optimizer deltas."""
from contextlib import ExitStack
import hashlib
import json
import errno
import os
from pathlib import Path
import shutil
import signal
from tempfile import TemporaryDirectory
from time import monotonic
import tomllib
from unittest.mock import patch

import numpy as np
import torch

from avito_ranker.features.trajectory_encoder import train
from . import compact_content, encoder_memory as memory, packed_targets
from .encoder_resume import NATIVE_SHA, SPARSE_PREFIXES, Snapshots, resumable
from .storage import digest


def write_record(file, data):
    temp = file.with_suffix(".pending")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(file)


def marker(inputs, name):
    result = list(inputs.rglob(name))
    if len(result) != 1:
        raise ValueError(f"Expected one mounted {name}, found {len(result)}")
    return result[0]


def corpus_files(manifest, scratch, expected, corpus="all"):
    if digest(manifest) != expected:
        raise ValueError("Mounted corpus manifest differs from the packaged input")
    record = json.loads(manifest.read_text())
    if record["corpus"] != corpus or (corpus == "all" and
            (record["sequences"],record["events"]) != (2588072,463552406)):
        raise ValueError("Wrong corpus for the migrated encoder")
    # Scratch also holds two float32 sparse-Adam moments of shape (40,251,464, 64).
    nbytes = record["total_bytes"]
    copy_local = shutil.disk_usage(scratch).free >= nbytes + (58 << 30)
    folder = scratch / "corpus" if copy_local else manifest.parent
    if copy_local:
        folder.mkdir()
    print(f"Verifying {nbytes:,} corpus bytes, local scratch copy={copy_local}", flush=True)
    for name, entry in record["files"].items():
        if Path(name).name != name:
            raise ValueError(name)
        source = manifest.parent / name
        if source.stat().st_size != entry["bytes"]:
            raise ValueError(f"Incomplete corpus file {name}")
        if copy_local:
            sha = hashlib.sha256()
            with source.open("rb") as inp, (folder/name).open("xb") as out:
                for block in iter(lambda: inp.read(8 << 20), b""):
                    sha.update(block)
                    out.write(block)
            value = sha.hexdigest()
        else:
            value = digest(source)
        if value != entry["sha256"]:
            raise ValueError(f"Corpus checksum differs for {name}")
        print(f"Verified corpus file {name}", flush=True)
    return folder


def checkpoint_chain(inputs, scratch, expected_base, segment):
    base = marker(inputs, "fdx-checkpoint.json")
    pointer = base.with_name("current.json")
    sha = digest(pointer)
    if sha != expected_base or json.loads(base.read_text())["pointer_sha256"] != sha:
        raise ValueError("Mounted base snapshot differs from the requested checkpoint")
    step = json.loads(pointer.read_text())["step"]
    base_view = scratch/"base"
    base_view.mkdir()
    (base_view/"current.json").symlink_to(pointer)
    (base_view/f"step-{step}").symlink_to(base.parent, target_is_directory=True)
    return extend_chain(inputs, base_view/"current.json", segment)


def extend_chain(inputs, base_pointer, segment):
    chain = [base_pointer]
    sha = expected_base = digest(base_pointer)
    step = json.loads(base_pointer.read_text())["step"]
    deltas = sorted((json.loads(f.read_text())["segment"], f) for f in inputs.rglob("fdx-delta.json"))
    if [i for i,_ in deltas] != list(range(1, segment)):
        raise ValueError("Missing or duplicate parent segment")
    for _, file in deltas:
        receipt = json.loads(file.read_text())
        pointer = file.with_name("current.json")
        if (receipt["base_sha256"] != expected_base or receipt["parent_sha256"] != sha
                or receipt["parent_step"] != step or receipt["step"] <= step):
            raise ValueError("Kaggle optimizer deltas do not form a continuation of the base run")
        step, sha = receipt["step"], digest(pointer)
        if sha != receipt["pointer_sha256"] or json.loads(pointer.read_text())["step"] != step:
            raise ValueError("Changed optimizer delta")
        chain.append(pointer)
    return chain


class SegmentSaved(Exception):
    """The complete segment is ready to mount from the next Kaggle session."""


class DeltaSnapshots(Snapshots):
    def __init__(self, folder, identity, chain, segment, deadline, max_steps, initial_hash=None, staging=None,profile=False):
        super().__init__(folder, identity, self.log_update, folder.parent/"save-request",profile=profile)
        self.chain = chain
        self.segment = segment
        self.parent_step = json.loads(chain[-1].read_text())["step"]
        self.deadline = deadline
        self.max_steps = max_steps
        self.seed_hash = initial_hash
        self.active_pointer = chain[0]
        self.stop_requested = False
        self.last_saved = self.parent_step
        self.writer = (Snapshots(staging,identity,self.log_update,self.request) if staging is not None else self)

    def readable(self):
        return None if self.active_pointer.name == "fdx-seed.json" else self.active_pointer

    def restore(self, model, dense, sparse, device, total):
        self.device = device
        if self.seed_hash:
            array = model.id_emb.weight.detach().cpu().numpy()
            if hashlib.sha256(memoryview(array).cast("B")).hexdigest() != self.seed_hash:
                raise ValueError("CPU initialization differs for ID rows absent from the base checkpoint")
        for pointer in self.chain:
            self.active_pointer = pointer
            step = super().restore(model, dense, sparse, device, total)
            print(f"Restored optimizer, model and RNG at step {step}/{total}", flush=True)
        # Changed rows in this segment overlay earlier snapshots at their original slot numbers.
        for rows in self.visited.values():
            rows.fill(False)
        self.last = monotonic()
        self.restored_at = self.last
        return step

    def log_update(self, step, total):
        if step == self.parent_step+1 or step%20 == 0 or step == total:
            progress = dict(model=self.identity["model"], restored_step=self.parent_step, step=step,
                            logical_steps=total, segment=self.segment, elapsed_since_restore=round(monotonic()-self.restored_at,3),
                            gpu=torch.cuda.get_device_name(self.device)
                            if self.device.type=="cuda" else str(self.device))
            write_record(self.folder.parent/"fdx-progress.json", progress)
            print("FDX optimizer update " + json.dumps(progress), flush=True)

    def after_step(self, step, model, dense, sparse, device, total):
        timings=self.finish_profile(step,device)
        if timings is not None:
            print("FDX encoder profile " + json.dumps(timings),flush=True)
        params = {k:p for k,p in model.named_parameters() if k.startswith(SPARSE_PREFIXES)}
        for name, p in params.items():
            if p.grad is not None:
                self.visited[name][p.grad._indices()[0].cpu().numpy()] = True
        self.update(step, total)
        if step == total:
            return
        stop = self.stop_requested or monotonic() >= self.deadline or (
            self.max_steps > 0 and step-self.parent_step >= self.max_steps)
        if step%8 == 0:
            size = sum(int(self.visited[name].sum())*(8+3*p[0].numel()*p.element_size()) for name,p in params.items())
            # On Kaggle large intermediate generations stay on ephemeral disk, leaving one small
            # recovery point in persistent output until the final segment is ready to publish.
            stop |= size >= (17_000_000_000 if self.writer is not self else 8_000_000_000)
        first = step==self.parent_step+1
        if not (stop or first) and monotonic()-self.last < 1800:
            return
        self.writer.visited = self.visited
        self.writer.save(step, model, dense, sparse, device, params)
        self.last_saved, self.last = step, monotonic()
        if stop or first or self.writer is self:
            self.publish_latest()
        print(f"Saved optimizer delta at step {step}/{total}", flush=True)
        if stop:
            raise SegmentSaved

    def publish_latest(self):
        if self.writer is not self:
            self.folder.mkdir(exist_ok=True,parents=True)
            old = json.loads(self.current.read_text())["step"] if self.current.exists() else None
            if old != self.last_saved:
                generation = f"step-{self.last_saved}"
                record = json.loads(self.writer.current.read_text())
                if record["step"]!=self.last_saved:
                    raise ValueError("The staged optimizer generation changed during publication")
                published = self.folder/generation
                with TemporaryDirectory(dir=self.folder) as temporary:
                    stage = Path(temporary)/generation
                    stage.mkdir()
                    for name, expected in record["sha256"].items():
                        if published.exists():
                            if digest(published/name)!=expected:
                                raise ValueError(f"Interrupted publication differs for {name}")
                            continue
                        src = self.writer.folder/generation/name
                        dst = stage/name
                        try:
                            os.link(src,dst)
                        except OSError as exc:
                            if exc.errno not in (errno.EXDEV,errno.EPERM,errno.EOPNOTSUPP):
                                raise
                            shutil.copyfile(src,dst)
                            if digest(dst)!=expected:
                                raise ValueError(f"Changed optimizer block while publishing {name}")
                    if not published.exists():
                        stage.rename(published)
                pending = self.current.with_suffix(".pending")
                pending.write_bytes(self.writer.current.read_bytes())
                pending.replace(self.current)
                if old is not None:
                    self.remove_generation(old)
        write_record(self.folder/"fdx-delta.json",dict(
            segment=self.segment,base_sha256=digest(self.chain[0]),parent_sha256=digest(self.chain[-1]),
            parent_step=self.parent_step,step=self.last_saved,pointer_sha256=digest(self.current),
        ))


def mapped(file):
    return np.load(file, mmap_mode="c")


def copy_table(values, device):
    source=torch.from_numpy(values)
    target=torch.empty_like(source,device=device)
    step=max(1,(64<<20)//(values.nbytes//len(values)))
    for i in range(0,len(values),step):
        target[i:i+step].copy_(source[i:i+step])
    return target


class KaggleBatchColumns(packed_targets.BatchColumns):
    """Read native token and target indices from spare GPU memory on the two-T4 machine."""
    def __init__(self,tokens,packed,device,n_opens,*,place=True):
        super().__init__(tokens,packed,device,n_opens)
        self.peer=None
        if place and torch.cuda.device_count()>1:
            peer=torch.device("cuda:1")
            self.stage(peer,max(0,torch.cuda.mem_get_info(peer)[0]-(768<<20)))

    def stage(self,peer,capacity):
        if self.peer is not None:
            raise ValueError("Corpus columns already placed")
        if self.items.nbytes>capacity:
            return {}
        arrays={}
        sizes={}
        try:
            for key in ("items","packed","et","es"):
                values=getattr(self,key)
                if values.nbytes<=capacity:
                    arrays[key]=copy_table(values,peer)
                    capacity-=values.nbytes
                    sizes[key]=values.nbytes
        except torch.OutOfMemoryError:
            arrays.clear()
            return {}
        probe=(torch.arange(513,device=self.device,dtype=torch.int64)*(len(self.items)-1)//512).view(3,171)
        expected=super().get(probe)
        for key,value in arrays.items():
            setattr(self,key,value)
        self.peer=peer
        self.index=None
        actual=self.get(probe)
        if any(not torch.equal(actual[k],v) for k,v in expected.items()):
            raise ValueError("Changed token or future-target values after GPU placement")
        self.index=None
        self.batch={}
        print("FDX verified corpus placement "+json.dumps(dict(device=str(peer),column_bytes=sizes)),flush=True)
        return sizes

    def get(self,index):
        if self.peer is None:
            return super().get(index)
        if self.index is index:
            return self.batch
        pos=index.to(self.peer,dtype=torch.int64)
        host=None
        def take(field):
            nonlocal host
            if isinstance(field,torch.Tensor):
                return field[pos]
            if host is None:
                host=index.cpu().numpy()
            return torch.from_numpy(np.ascontiguousarray(field[host]))
        delta=take(self.packed).to(self.peer)
        target=self.items[pos[...,None]+delta].masked_fill_(delta==0,-1)
        fields=dict(item=self.items[pos],et=take(self.et),es=take(self.es),
                    new=target[...,0],fe=target[...,1],opens=target[...,1:1+self.n_opens])
        self.batch={key:value.contiguous().to(self.device) for key,value in fields.items()}
        self.index=index
        return self.batch


class KaggleItems(memory.HostItems):
    """Keep the immutable item lookup tables on Kaggle's second GPU when they fit."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.peer = None

    def set_sampling_correction(self, *args):
        super().set_sampling_correction(*args)
        if torch.cuda.device_count() < 2:
            return
        table = self.tab.values
        arrays = (table.rows,table.index,self.has.values,self.cat.values,self.slot.values,self.logq.values)
        peer = torch.device("cuda:1")
        if torch.cuda.mem_get_info(peer)[0] < sum(a.nbytes for a in arrays)+(768<<20):
            return
        self.peer_tables=[copy_table(array,peer) for array in arrays]
        samples = torch.arange(257,dtype=torch.int64,device=self.tab.device)*(self.n_items-1)//256
        expected = super().select(samples,correction=True)
        self.peer = peer
        actual = self.select(samples,correction=True)
        if any(not torch.equal(x,y) for x,y in zip(actual,expected,strict=True)):
            raise ValueError("Item lookups differ on the second GPU")
        self.use_device_metadata()
        print(f"Verified item lookups on GPU 1, {sum(a.nbytes for a in arrays):,} immutable bytes",flush=True)

    def use_device_metadata(self):
        # The training loss now gathers these same fields from peer_tables. The host
        # slots and logQ alone otherwise retain almost 900 MB beside the Adam moments.
        self.has,self.cat,self.slot,self.logq=self.peer_tables[2:]
        values=self.corpus_items.values
        primary=self.tab.device
        if torch.cuda.mem_get_info(primary)[0]<(10<<30)+values.nbytes:
            return
        ids=copy_table(values,primary)
        probe=torch.arange(257,device=primary,dtype=torch.int64)*(len(ids)-1)//256
        if not torch.equal(ids[probe],self.corpus_items[probe]):
            raise ValueError("The uniform negative item population changed on the training GPU")
        self.corpus_items=ids

    def select(self,items,correction=False,cache_pool=False):
        if self.peer is None:
            return super().select(items,correction,cache_pool)
        if cache_pool and self.cached_pool is not None and self.cached_pool[0] is items:
            return self.cached_pool[1]
        rows,index,has,category,slot,logq = self.peer_tables
        ids = items.clamp_min(0).to(self.peer,dtype=torch.int64)
        device = self.tab.device
        features = (rows[index[ids].long()].to(device),has[ids].to(device),
                    category[ids].to(device,dtype=torch.int64),slot[ids].to(device,dtype=torch.int64))
        if correction:
            features += (logq[ids].to(device),)
        if cache_pool:
            self.cached_pool = (items,features)
        return features


def check_cuda_ops(device):
    """Exercise the BF16 attention, sampled-softmax and backward ops before loading a big checkpoint."""
    with torch.random.fork_rng(devices=[device.index]):
        q = torch.randn((256,64),device=device,dtype=torch.bfloat16,requires_grad=True)
        k = torch.randn((1024,64),device=device,dtype=torch.bfloat16,requires_grad=True)
        pos = torch.zeros(256,device=device,requires_grad=True)
        bias = torch.zeros(1024,device=device,requires_grad=True)
        scale = torch.tensor(0.1,device=device,requires_grad=True)
        target = torch.arange(256,device=device)
        pool = torch.arange(1024,device=device)
        fused = torch.cuda.get_device_capability(device)[0]>=8
        with torch.autocast("cuda",dtype=torch.bfloat16):
            states = q.reshape(1,4,64,64)
            attention = torch.nn.functional.scaled_dot_product_attention(states,states,states,
                                                                          is_causal=True,dropout_p=0.05)
            loss,_ = memory.TiledNegatives.apply(q,k,pos,scale,torch.zeros_like(bias),bias,target,pool,128,fused)
        (loss+attention.float().mean()).backward()
        if not all(torch.isfinite(a.grad).all().item() for a in (q,k,pos,bias,scale)):
            raise ValueError("Nonfinite gradients in the assigned accelerator's BF16 operations")
        torch.cuda.synchronize(device)
    print("Verified BF16 causal attention and sampled-softmax backward on the assigned GPU",flush=True)


def gpu_device(output, scratch):
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle assigned a session without a CUDA device")
    capabilities = dict(gpu=torch.cuda.get_device_name(device), devices=torch.cuda.device_count(),
                        capability=torch.cuda.get_device_capability(device), torch=str(torch.__version__),
                        cuda=torch.version.cuda, scratch_free=shutil.disk_usage(scratch).free)
    print("FDX runtime " + json.dumps(capabilities), flush=True)
    write_record(output/"fdx-runtime.json", capabilities)
    check_cuda_ops(device)
    return device


def train_segment(inputs, output, scratch, source, started):
    device = gpu_device(output, scratch)
    segment = int(os.environ["FDX_SEGMENT"])
    chain = checkpoint_chain(inputs, scratch, os.environ["FDX_BASE_SHA"], segment)
    recipe_file = source/"configs/recipes/encoder.toml"
    identity = dict(model="all_id64", recipe=digest(recipe_file), trainer=NATIVE_SHA, torch=str(torch.__version__))
    if any(json.loads(p.read_text())["identity"] != identity for p in chain):
        raise ValueError(f"Incompatible source, recipe or PyTorch build on Kaggle: {identity}")
    folder = corpus_files(marker(inputs, "fdx-corpus.json"), scratch, os.environ["FDX_CORPUS_SHA"])
    recipe = tomllib.loads(recipe_file.read_text())
    staging = scratch/"snapshots" if shutil.disk_usage(scratch).free >= (56<<30) else None
    state = DeltaSnapshots(output/"optimizer-delta", identity, chain, segment, started+10*3600,
                           int(os.environ["FDX_MAX_STEPS"]), os.environ.get("FDX_INITIAL_ID_SHA"),staging,profile=True)
    model = fit_segment("all", "id64", recipe, device, folder, folder, scratch, output, state)
    if model is None:
        return
    weights = output/"ckpt_v3.pt"
    temp = weights.with_suffix(".pending")
    torch.save({"model":model.state_dict()}, temp)
    sha = digest(temp)
    temp.replace(weights)
    progress = json.loads((output/"fdx-progress.json").read_text())
    if progress["step"] != progress["logical_steps"]:
        raise ValueError("The final model has not completed its published updates")
    write_record(output/"fdx-complete.json", dict(**progress,weights_sha256=sha))
    if state.current.exists():
        state.retire()
        (state.folder/"fdx-delta.json").unlink(missing_ok=True)


def fit_segment(corpus, variant, recipe, device, folder, content, scratch, output, state, counts=None):
    corpus_key = "all" if corpus == "no_test" else corpus
    content_key = recipe["corpora"][corpus]["content_table"]
    config = scratch/"paths.toml"
    config.write_text(f'root = {json.dumps(str(scratch))}\n[encoder.corpus]\n{corpus_key} = {json.dumps(str(folder))}\n'
                      f'[encoder.content]\n{content_key} = {json.dumps(str(content/"rows.npy"))}\n'
                      f'{content_key}_mask = {json.dumps(str(content/"item_has.npy"))}\n')
    os.environ["AVITO_PATHS"] = str(config)
    def stop_after_update(*_):
        state.stop_requested = True
    signal.signal(signal.SIGTERM, stop_after_update)
    torch.set_num_threads(min(4, len(os.sched_getaffinity(0))))
    with ExitStack() as stack:
        # The portable manifest binds these derived lookups to the verified local corpus by content hash.
        stack.enter_context(patch.object(compact_content, "ready", return_value=(content/"rows.npy",content/"index.npy")))
        if counts is not None:
            stack.enter_context(patch.object(memory, "host_counts", return_value=counts))
        stack.enter_context(patch.object(packed_targets, "checked", return_value=folder/"relative-targets.npy"))
        stack.enter_context(patch.object(packed_targets, "BatchColumns", KaggleBatchColumns))
        stack.enter_context(patch.object(memory, "host_categories", return_value=mapped(folder/"category.npy")))
        stack.enter_context(patch.object(memory, "host_start_targets", return_value=mapped(folder/"start-targets.npy")))
        stack.enter_context(patch.object(memory, "resident_array", mapped))
        stack.enter_context(patch.object(memory, "HostItems", KaggleItems))
        stack.enter_context(memory.offloaded(scratch/"moments"))
        stack.enter_context(resumable(state))
        try:
            return train.fit_encoder(corpus,variant,recipe,device,lambda line: print(line,flush=True))
        except SegmentSaved:
            return
        except (OSError,RuntimeError) as exc:
            if state.last_saved == state.parent_step:
                raise
            state.publish_latest()
            write_record(output/"fdx-interruption.json", dict(step=state.last_saved,error=str(exc)))
            print(f"Recoverable segment through step {state.last_saved}, interrupted by {exc}",flush=True)
            return


def main():
    started = monotonic()
    candidates = [p for p in (Path("/kaggle/temp"),Path("/tmp")) if p.is_dir()]
    temp = max(candidates, key=lambda p: shutil.disk_usage(p).free)
    with TemporaryDirectory(dir=temp) as scratch:
        train_segment(Path("/kaggle/input"), Path("/kaggle/working"), Path(scratch), Path(os.environ["FDX_SOURCE"]), started)


if __name__ == "__main__":
    main()
