"""Run the upstream trajectory objective with host-resident tables and tiled sampled softmax."""
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
import fcntl
import hashlib
import inspect
import json
import math
import os
import tempfile
from types import MethodType
from unittest.mock import patch

import numpy as np
import numba as nb
import torch
from torch import nn
from torch.optim import _functional as optim_functional
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from avito_ranker.data.flatten import SPLITS
from avito_ranker.features.trajectory_encoder import score, train
from avito_ranker.features.trajectory_encoder.files import content_files, corpus_dir
from avito_ranker.features.trajectory_encoder.tables import ItemTables
from avito_ranker.paths import path, root
from .hot_arrays import active_file
from . import compact_content, packed_targets
from .storage import read_payload


def cached_array(corpus, name, inputs, make, configuration=()):
    """Keep derived integer tables across the ten trainings and their scoring passes."""
    stamps = [inspect.getsource(make),configuration]
    for file in inputs:
        stat = file.stat()
        stamps.append((str(file), stat.st_size, stat.st_mtime_ns))
    version = hashlib.sha256(json.dumps(stamps).encode()).hexdigest()[:16]
    directory = root() / "encoder-lookups" / corpus
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (name + "-" + version + ".npy")
    with (directory / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not target.is_file():
            pending = target.with_suffix(".partial")
            with pending.open("wb") as stream:
                np.save(stream, make())
            pending.replace(target)
    return np.load(target, mmap_mode="c")


def host_counts(corpus):
    folder = corpus_dir(corpus)
    names = ("item_cnt", "item_cnt_fe", "item_cnt_new")
    if corpus != "no_test":
        return [np.load(folder / (k + ".npy"), mmap_mode="c") for k in names]
    split_file, off_file = folder / "seq_split.npy", folder / "seq_off.npy"
    codes = np.load(split_file, mmap_mode="r")
    off = np.load(off_file, mmap_mode="r")
    selected = np.flatnonzero(codes == SPLITS.index("test"))
    runs = np.split(selected, np.flatnonzero(np.diff(selected) != 1) + 1)
    spans = [(int(off[r[0]]), int(off[r[-1]+1])) for r in runs if len(r)]
    result = []
    for count_name, tokens in zip(names, ("tok_item", "tgt_fe", "tgt_new"), strict=True):
        count_file, token_file = folder/(count_name+".npy"), folder/(tokens+".npy")
        def remove_test():
            count = np.load(count_file)
            all_values = np.load(token_file, mmap_mode="r")
            for a, b in spans:
                for start in range(a, b, 1_000_000):
                    values = all_values[start:min(start+1_000_000,b)]
                    np.subtract.at(count, values[values >= 0], 1)
            if np.any(count < 0):
                raise ValueError("Excluded test events exceed their corpus counts")
            return count
        result.append(cached_array(corpus, count_name, [count_file,token_file,split_file,off_file], remove_test))
    return result


def host_categories(folder,n_items):
    sources = [folder/"tok_item.npy",folder/"tok_cat.npy"]
    sources += [path("data.flat")/split/(k+".npy") for split in SPLITS for k in ("cand_item_id","cand_category_id")]
    def gather():
        category = np.zeros(n_items,"i1")
        for item_file,category_file in zip(sources[::2],sources[1::2],strict=True):
            ids = np.load(active_file(item_file),mmap_mode="r")
            values = np.load(active_file(category_file),mmap_mode="r")
            for lo in range(0,len(ids),2_000_000):
                span = slice(lo,lo+2_000_000)
                category[ids[span]] = values[span]
        return category
    return cached_array(folder.name,"category",sources,gather,(n_items,))


def host_start_targets(folder,offsets,tokens):
    sources = [folder/(k+".npy") for k in ("seq_off","tok_item","tok_et","tok_es")]
    return cached_array(folder.name,"start-targets",sources,lambda:np.stack(train._start_targets(offsets,*tokens)))


class HostArray:
    """Move the requested gather to the GPU, leaving the full backing array on the host."""
    def __init__(self,values,device):
        self.values = values
        self.device = torch.device(device)

    def __getitem__(self,index):
        rows = self.values[index.to("cpu").numpy()]
        return torch.from_numpy(np.asarray(rows)).to(self.device,non_blocking=True)

    def __len__(self):
        return len(self.values)

    @property
    def shape(self):
        return self.values.shape


def resident_array(file):
    """Read a table sequentially once; random item gathers can then index anonymous RAM."""
    source = np.load(file,mmap_mode="r")
    if not source.flags.c_contiguous:
        raise ValueError(f"Expected a contiguous encoder table: {file}")
    return resident_values(file,source.shape,source.dtype,source.offset)


def resident_values(file,shape,dtype,offset=0):
    values = np.empty(shape,dtype=dtype)
    buf = memoryview(values).cast("B")
    with read_payload(file,offset) as (reader,regular):
        pos = 0
        while pos < len(buf):
            n = reader.readinto(buf[pos:pos+(1<<20)])
            if not n:
                raise OSError(f"Incomplete encoder table {file}")
            pos += n
            if regular and pos % (64<<20) == 0:
                os.posix_fadvise(reader.fileno(),offset+pos-(64<<20),64<<20,os.POSIX_FADV_DONTNEED)
    return values


class HostCorpus(train.CorpusOnGpu):
    def __init__(self,device,corpus,n_feed_open_targets):
        folder = corpus_dir(corpus)

        def host(name):
            return np.load(active_file(folder/(name+".npy")),mmap_mode="c")

        self.exclude_test = corpus=="no_test"
        self.sequence_split = host("seq_split")
        self.off_np = host("seq_off")
        packed = packed_targets.checked(folder)
        if packed is None:
            tokens = [host("tok_"+k) for k in ("item","et","es")]
            self.item,self.et,self.es = [HostArray(a,device) for a in tokens]
            self.tgt = {k:HostArray(host("tgt_"+k),device) for k in ("fe","new")}
            self.feed_opens = HostArray(host("tgt_fe_multi")[:,:n_feed_open_targets],device)
        else:
            tokens = [resident_array(active_file(folder/("tok_"+k+".npy"))) for k in ("item","et","es")]
            columns = packed_targets.BatchColumns(tokens,resident_array(packed),device,n_feed_open_targets)
            self.item,self.et,self.es = [columns.column(k) for k in ("item","et","es")]
            self.tgt = {k:columns.column(k) for k in ("fe","new")}
            self.feed_opens = columns.column("opens")
        first = host_start_targets(folder,self.off_np,tokens)
        self.start_tgt = {k:torch.from_numpy(a).to(device) for k,a in zip(("fe","new"),first,strict=True)}
        self.off = torch.from_numpy(self.off_np).to(device)
        self.lens_np = np.diff(self.off_np)
        self.lens = torch.from_numpy(self.lens_np).to(device)


class HostItems(ItemTables):
    def __init__(self,device,corpus,min_count,content,*,resident=False,host_metadata=False):
        table,mask = content_files(content)
        local = active_file(table)
        smaller=compact_content.ready(table,mask,root()) if resident else None
        if smaller:
            values=compact_content.IndexedContent(*(resident_array(f) for f in smaller))
        else:
            values = resident_array(local) if resident else np.load(local,mmap_mode="c")
        self.n_items = len(values)
        self.tab = HostArray(values,device)
        self.host_metadata = host_metadata
        self.has = self.place(np.load(mask))
        count,self.count_fe,self.count_new = host_counts(corpus)
        known = np.flatnonzero(count>=min_count)
        self.n_id = len(known)
        slot = np.zeros(self.n_items,"i4")
        slot[known] = np.arange(1,len(known)+1,dtype="i4")
        self.slot = self.place(slot)
        self.corpus_items = self.place(np.flatnonzero(count>0).astype("i4"))
        folder = corpus_dir(corpus)
        category = host_categories(folder,self.n_items)
        if host_metadata:
            category=resident_array(Path(category.filename))
        self.cat = self.place(category)
        self.logq = None
        self.cached_pool = None

    def place(self,values):
        if self.host_metadata:
            return HostArray(values,self.tab.device)
        return torch.from_numpy(values).to(self.tab.device)

    def select(self,items,correction=False,cache_pool=False):
        if cache_pool and self.cached_pool is not None and self.cached_pool[0] is items:
            return self.cached_pool[1]
        rows=items.clamp_min(0).cpu().numpy()
        def take(column):
            return torch.from_numpy(np.asarray(column.values[rows])).to(self.tab.device,non_blocking=True)
        features=(take(self.tab),take(self.has),take(self.cat).long(),take(self.slot).long())
        if correction:
            features+= (take(self.logq),)
        if cache_pool:
            self.cached_pool=(items,features)
        return features

    def rep(self,model,items,valid=None,id_drop=0.):
        if not self.host_metadata:
            return super().rep(model,items,valid,id_drop)
        content,has,cat,slot=self.select(items)
        if valid is not None:
            has=has & valid
        return model.item_rep(content,has,cat,slot,id_drop)

    def set_sampling_correction(self,*args):
        n_fe,n_new,n_uniform = args
        sf,sn = self.count_fe.sum(),self.count_new.sum()
        logq = np.empty(self.n_items,np.float32)
        for lo in range(0,self.n_items,1_000_000):
            span = slice(lo,lo+1_000_000)
            q = (n_fe*self.count_fe[span]/sf+n_new*self.count_new[span]/sn+n_uniform/len(self.corpus_items)).astype(np.float32)
            logq[span] = np.log(np.maximum(q,1e-12))
        self.logq = self.place(logq)
        del self.count_fe,self.count_new


class HostEmbedding(nn.Module):
    def __init__(self,embedding):
        super().__init__()
        self.weight = embedding.weight
        self.padding_idx = embedding.padding_idx

    def forward(self,slots):
        values = F.embedding(slots.to("cpu"),self.weight,padding_idx=self.padding_idx,sparse=True)
        return values.to(slots.device)


def move_model(model,device,copy_ids=False):
    # Preserve native seeded initialisation, parameter names and checkpoint format.
    ids,bias = model.id_emb,model.id_bias
    if copy_ids:
        for layer in (ids,bias):
            if layer is not None:
                layer.weight = nn.Parameter(layer.weight.detach().clone(),requires_grad=layer.weight.requires_grad)
    model.id_emb,model.id_bias = None,None
    nn.Module.to(model,device)
    model.id_emb = HostEmbedding(ids)
    if bias is not None:
        model.id_bias = HostEmbedding(bias)
    def protect(original):
        def forward_checkpoint(*args):
            if not torch.is_grad_enabled():
                return original(*args)
            return checkpoint(original,*args,use_reentrant=False)
        return forward_checkpoint
    model.item_rep = protect(model.item_rep)
    model.out_vec = protect(model.out_vec)
    for block in model.blocks:
        block.forward = protect(block.forward)
    return model


native_model = train.build_model


def build_model(*args,**kwargs):
    model = native_model(*args,**kwargs)
    model.to = MethodType(move_model,model)
    return model


def negative_chunk(products,positive_logit,scale,logq,bias,target,pool):
    logits = scale*products-logq[None,:]+bias[None,:]
    logits = logits.masked_fill(pool[None,:]==target[:,None],-1e4)
    logz = torch.logsumexp(torch.cat((positive_logit[:,None],logits),1),1)
    with torch.no_grad():
        beaten = (positive_logit[:,None]>logits).float().mean(1)
    return logz,beaten


class TiledNegatives(torch.autograd.Function):
    @staticmethod
    def forward(ctx,query,negatives,positive,scale,logq,bias,target,pool,chunk,fused):
        ctx.chunk = chunk
        ctx.fused = fused
        if fused:
            from .negative_kernels import statistics
        normalizers,beaten = [],[]
        for lo in range(0,len(query),chunk):
            part = slice(lo,lo+chunk)
            products = query[part]@negatives.T
            if fused:
                a,b = statistics(scale*products,positive[part],logq,bias,target[part],pool)
            else:
                a,b = negative_chunk(products,positive[part],scale,logq,bias,target[part],pool)
            normalizers.append(a)
            beaten.append(b)
        mean_beaten = torch.cat(beaten).mean()
        logz = torch.cat(normalizers)
        ctx.save_for_backward(query,negatives,positive,scale,logq,bias,target,pool,logz)
        ctx.mark_non_differentiable(mean_beaten)
        return (logz-positive).mean(),mean_beaten

    @staticmethod
    def backward(ctx,grad_loss,_grad_beaten):
        query,negatives,positive,scale,logq,bias,target,pool,logz = ctx.saved_tensors
        dq,dp = torch.empty_like(query),torch.empty_like(positive)
        # One rounding to bf16 for each negative's gradient, after all query tiles.
        dn = torch.zeros_like(negatives,dtype=torch.float32)
        ds,db = torch.zeros_like(scale),torch.zeros_like(bias)
        upstream = grad_loss/len(query)
        if ctx.fused:
            from .negative_kernels import weights as fused_weights
        for lo in range(0,len(query),ctx.chunk):
            part = slice(lo,lo+ctx.chunk)
            q = query[part]
            with torch.enable_grad():
                products = (q@negatives.T).detach().requires_grad_()
                s = scale.detach().requires_grad_()
                scaled=s*products
                with torch.no_grad():
                    gp = (positive[part]-logz[part]).exp()*upstream-upstream
                    if ctx.fused:
                        weights=fused_weights(scaled,logq,bias,target[part],pool,logz[part],upstream)
                    else:
                        logits=scaled-logq[None,:]+bias[None,:]
                        masked=pool[None,:]==target[part,None]
                        weights=(logits-logz[part,None]).masked_fill_(masked,-torch.inf).exp_().mul_(upstream)
                    gb=weights.sum(0)
                g,gs = torch.autograd.grad(scaled,(products,s),weights.to(scaled.dtype))
            dq[part] = g@negatives
            dp[part] = gp
            if g.dtype in (torch.float16,torch.bfloat16) and g.is_cuda and torch.cuda.get_device_capability(g.device)[0] >= 8:
                dn += torch.mm(g.T,q,out_dtype=torch.float32)
            else:
                dn += g.T.float()@q.float()
            ds += gs
            db += gb
        return dq,dn.to(negatives.dtype),dp,ds,None,db,None,None,None,None


def tiled_softmax(model,items,query,target,pool,scale,id_drop,chunk=512,fused=None):
    # Draw item dropout once per whole head, in the same order as in the released trainer.
    if getattr(items,"host_metadata",False):
        def gather(ids,cache_pool=False):
            content,has,cat,slot,logq=items.select(ids,correction=True,cache_pool=cache_pool)
            return model.out_vec(model.item_rep(content,has,cat,slot,id_drop)),logq,slot
        vp,positive_logq,positive_slot = gather(target)
        vn,logq,negative_slot = gather(pool,True)
    else:
        vp = model.out_vec(items.rep(model,target,id_drop=id_drop))
        vn = model.out_vec(items.rep(model,pool,id_drop=id_drop))
        positive_logq,positive_slot=items.logq[target.long()],items.slot[target.long()]
        logq,negative_slot=items.logq[pool.long()],items.slot[pool.long()]
    lp = scale*(query*vp).sum(-1)-positive_logq+model.bias(positive_slot)
    bias = model.bias(negative_slot)
    dtype = torch.get_autocast_dtype(query.device.type) if torch.is_autocast_enabled(query.device.type) else query.dtype
    if fused is None:
        fused=(query.is_cuda and torch.cuda.get_device_capability(query.device)[0]>=8
               and len(pool)<=16384 and lp.dtype==torch.float32)
    if fused:
        lp,logq,bias,target,pool=(v.contiguous() for v in (lp,logq,bias,target,pool))
    return TiledNegatives.apply(query.to(dtype),vn.to(dtype),lp,scale,logq,bias,target,pool,chunk,fused)


class MappedSparseAdam(torch.optim.SparseAdam):
    """Use the native SparseAdam update on file-backed host moments."""
    def __init__(self,params,*,lr,folder):
        super().__init__(params,lr=lr)
        for i,param in enumerate(self.param_groups[0]["params"]):
            state = self.state[param]
            state["step"] = 0
            for name in ("exp_avg","exp_avg_sq"):
                file = Path(folder)/f"{i}-{name}.f32"
                state[name] = torch.from_file(str(file),shared=True,size=param.numel(),dtype=param.dtype).view_as(param)


@nb.njit(cache=True,parallel=True)
def update_active_moments(moment,variance,compact,gradient,b1,b2,maximize,numerator,denominator):
    """Update first and second moments for unique rows in PyTorch's float32 operation order."""
    for i in nb.prange(len(compact)):
        slot=compact[i]
        for j in range(gradient.shape[1]):
            g=-gradient[i,j] if maximize else gradient[i,j]
            old_m,old_v=moment[slot,j],variance[slot,j]
            m=(g-old_m)*b1+old_m
            v=(g*g-old_v)*b2+old_v
            moment[slot,j],variance[slot,j]=m,v
            numerator[i,j],denominator[i,j]=m,v


class CompactSparseAdam(MappedSparseAdam):
    """Store first-touched moments consecutively and update only coalesced rows."""
    def __init__(self,params,*,lr,folder):
        super().__init__(params,lr=lr,folder=folder)
        self.mapping = {p:np.full(len(p),-1,np.int32) for p in self.param_groups[0]["params"]}
        self.used = {p:0 for p in self.mapping}

    def stored_rows(self,p,rows,create=False):
        # Callers supply unique original rows, after coalescing the gradient or reading a checkpoint.
        keys=rows.numpy()
        table=self.mapping[p]
        locations=table[keys]
        missing=locations<0
        if missing.any():
            if not create:
                raise ValueError("An optimizer moment was requested before its first update")
            first=self.used[p]
            stop=first+int(missing.sum())
            locations[missing]=np.arange(first,stop,dtype=np.int32)
            table[keys[missing]]=locations[missing]
            self.used[p]=stop
        return torch.from_numpy(locations.astype(np.int64))

    @torch.no_grad()
    def step(self,closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():
                loss=closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state=self.state[p]
                state["step"]+=1
                grad=p.grad.coalesce()
                if not grad.values().numel():
                    continue
                rows=grad.indices()[0]
                compact=self.stored_rows(p,rows,create=True)
                b1,b2=group["betas"]
                if p.dtype==torch.float32 and p.ndim==2:
                    rate=-group["lr"]*math.sqrt(1-b2**state["step"])/(1-b1**state["step"])
                    values=grad.values()
                    numer,denom=torch.empty_like(values),torch.empty_like(values)
                    update_active_moments(state["exp_avg"].numpy(),state["exp_avg_sq"].numpy(),compact.numpy(),
                                          values.numpy(),np.float32(1-b1),np.float32(1-b2),group.get("maximize",False),
                                          numer.numpy(),denom.numpy())
                    denom.sqrt_().add_(group["eps"])
                    p.index_add_(0,rows,rate*numer.div_(denom))
                    continue
                weights=p.index_select(0,rows)
                m=state["exp_avg"].index_select(0,compact)
                v=state["exp_avg_sq"].index_select(0,compact)
                local=torch.sparse_coo_tensor(torch.arange(len(rows))[None,:],grad.values(),
                                              weights.shape,is_coalesced=True)
                optim_functional.sparse_adam([weights],[local],[m],[v],[state["step"]],eps=group["eps"],
                                             beta1=b1,beta2=b2,lr=group["lr"],maximize=group.get("maximize",False))
                p.index_copy_(0,rows,weights)
                state["exp_avg"].index_copy_(0,compact,m)
                state["exp_avg_sq"].index_copy_(0,compact,v)
        return loss


@contextmanager
def offloaded(scratch):
    scratch.mkdir(parents=True,exist_ok=True)
    with ExitStack() as stack:
        tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=scratch))
        for module,name,new in ((train,"ItemTables",partial(HostItems,resident=True,host_metadata=True)),(score,"ItemTables",HostItems),
                                (train,"CorpusOnGpu",HostCorpus),(train,"build_model",build_model),
                                (score,"build_model",build_model),(train,"sampled_softmax",tiled_softmax),
                                (torch.optim,"SparseAdam",partial(CompactSparseAdam,folder=tmp))):
            stack.enter_context(patch.object(module,name,new))
        yield
