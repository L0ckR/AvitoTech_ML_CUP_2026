"""Score the published logical feed chunks while keeping candidate similarity tensors bounded."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from avito_ranker.data.flatten import feed_offsets, read_feeds, read_flat, rows_of_feeds
from avito_ranker.features.trajectory_encoder import score
from avito_ranker.features.trajectory_encoder.files import SCORE_KEYS
from avito_ranker.features.trajectory_encoder.model import rotary_tables
from avito_ranker.features.trajectory_encoder.tables import ItemTables
from avito_ranker.model.blocks import tf32_matmul

from .compact_content import IndexedContent
from .encoder_memory import HostArray, move_model, native_model
from .storage import digest


class FeedChunk(score.FeedChunk):
    def __init__(self, device, n_hist, history, n_cand, cand_item):
        if len(n_hist) and not n_hist.any():
            history = {k:np.zeros(1,dtype=v.dtype) for k,v in history.items()}
        super().__init__(device,n_hist,history,n_cand,cand_item)


class ScoringItems:
    rep = ItemTables.rep

    def __init__(self, device, count, category, rows, index, has, min_count):
        if not len(count)==len(category)==len(index)==len(has) or rows.shape[1:]!=(128,):
            raise ValueError("The content and item tables have different vocabularies")
        slots = np.empty(len(count),np.int32)
        known = 0
        for start in range(0,len(count),1_000_000):
            span = slice(start,start+1_000_000)
            eligible = count[span] >= min_count
            ordinal = known + np.cumsum(eligible,dtype=np.int32)
            slots[span] = np.where(eligible,ordinal,0)
            known = int(ordinal[-1])
        self.n_id = known
        self.tab = HostArray(IndexedContent(rows,index),device)
        self.has,self.cat,self.slot = [HostArray(a,device) for a in (has,category,slots)]


def history_vectors(model, items, chunk):
    device = chunk.item.device
    newest = score.NEWEST_HISTORY
    queries = {k:torch.zeros((chunk.n,model.d),device=device) for k in score.HEADS}
    vectors = torch.zeros((chunk.n,newest,model.d),device=device)
    present = torch.zeros((chunk.n,newest),dtype=torch.bool,device=device)
    id_vectors = torch.zeros((chunk.n,newest,model.id_emb.weight.shape[1]),device=device)
    order = np.argsort(chunk.n_hist_np,kind="stable")
    batch = max(1,score.TOKEN_BUDGET//score.MAX_HISTORY_WITH_START)
    for start in range(0,len(order),batch):
        selected = torch.from_numpy(order[start:start+batch]).to(device)
        index,mask,longest = score.padded_index(chunk.off,chunk.lens,selected)
        if longest==0:
            index = torch.zeros((len(selected),1),dtype=torch.long,device=device)
            mask = torch.zeros_like(index,dtype=torch.bool)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=device.type=="cuda"):
            item = torch.where(mask,chunk.item[index],0)
            rep = items.rep(model,item,valid=mask)
            hidden = model.encode(rep,chunk.et[index].long()*mask,chunk.es[index].long()*mask)
        last = chunk.lens[selected]
        rows = torch.arange(len(selected),device=device)
        state = hidden[rows,last].float()
        for head in queries:
            queries[head][selected] = model.query(state,head)
        pos = last[:,None]-1-torch.arange(newest,device=device)[None,:]
        ok = pos>=0
        pos = pos.clamp_min(0)
        vectors[selected] = model.out_vec(rep.float()[rows[:,None],pos])*ok[...,None]
        present[selected] = ok
        slots = items.slot[item.long()[rows[:,None],pos]].long()*ok
        id_vectors[selected] = F.normalize(model.id_emb(slots).float(),dim=-1)*(slots>0)[...,None]
    return queries,vectors,present,id_vectors


@torch.no_grad()
def score_chunk(model, items, chunk, similarity_rows=8192, candidate_rows=500_000):
    if similarity_rows<=0 or candidate_rows<=0:
        raise ValueError("Scoring block sizes must be positive")
    device = chunk.item.device
    model.eval()
    try:
        queries,history,valid,history_ids = history_vectors(model,items,chunk)
        scale = model.logit_scale.exp().clamp(max=100.0)
        output = {k:np.empty(len(chunk.c_item),np.float32) for k in SCORE_KEYS}
        for start in range(0,len(chunk.c_item),candidate_rows):
            it = chunk.c_item[start:start+candidate_rows]
            ids = it.long()
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=device.type=="cuda"):
                rep = items.rep(model,it)
                no_id = model.item_rep(items.tab[ids],items.has[ids],items.cat[ids].long(),torch.zeros_like(ids))
            vec = model.out_vec(rep.float())
            vec_noid = model.out_vec(no_id.float())
            del rep,no_id
            slots = items.slot[ids].long()
            id_vec = F.normalize(model.id_emb(slots).float(),dim=-1)
            bias = model.bias(slots) if model.id_bias is not None else torch.zeros(len(it),device=device)
            for offset in range(0,len(it),similarity_rows):
                end = min(offset+similarity_rows,len(it))
                src,dst = slice(offset,end),slice(start+offset,start+end)
                feeds = chunk.c_feed[dst]
                for head,query in queries.items():
                    q = query[feeds]
                    output[head][dst] = (scale*(q*vec[src]).sum(-1)+bias[src]).cpu().numpy()
                    if head=="fe":
                        output["fe_noid"][dst] = (scale*(q*vec_noid[src]).sum(-1)).cpu().numpy()
                cosine = torch.einsum("nd,nkd->nk",vec[src],history[feeds]).masked_fill(~valid[feeds],-2.0)
                output["hmax32"][dst] = cosine.max(1).values.cpu().numpy()
                output["hmax8"][dst] = cosine[:,:8].max(1).values.cpu().numpy()
                recent = history_ids[feeds]
                cos_id = torch.einsum("nd,nkd->nk",id_vec[src],recent)
                cos_id = cos_id.masked_fill((recent.abs().sum(-1)==0)|(slots[src]==0)[:,None],-2.0)
                output["idmax32"][dst] = cos_id.max(1).values.cpu().numpy()
        return output
    finally:
        model.train()


def feed_chunks(device, split, feed_ids, chunk_feeds):
    """Read only the current native chunk, including for noncontiguous train feeds."""
    if chunk_feeds<=0:
        raise ValueError("Empty feed chunk")
    table = read_feeds(split)
    h,m,ho,co = [table[k].to_numpy().astype(np.int64,copy=False) for k in ("H","M","hist_off","cand_off")]
    history = {k:read_flat(split,"hist_"+k) for k in ("item_id","event_type","event_source")}
    candidates = read_flat(split,"cand_item_id")
    for start in range(0,len(feed_ids),chunk_feeds):
        ids = feed_ids[start:start+chunk_feeds]
        lengths = h[ids]
        offsets = feed_offsets(lengths)
        ordered = {}
        for name,source in history.items():
            array = np.empty(int(lengths.sum()),source.dtype)
            score.reverse_gather(ho[ids],lengths,source,offsets,array)
            ordered[name] = array
        indices = rows_of_feeds(co[ids],m[ids])
        yield indices,FeedChunk(device,lengths,ordered,m[ids],candidates[indices])


def chunks(model, items, split, feed_ids, chunk_feeds, **scoring):
    """Yield candidate-row indices and scores in the upstream target's original batches."""
    with tf32_matmul(True,cudnn=True):
        for indices,chunk in feed_chunks(items.tab.device,split,feed_ids,chunk_feeds):
            yield indices,score_chunk(model,items,chunk,**scoring)


def stored_model(file, n_id, recipe, variant, device, *, copy_ids=False):
    with torch.device("meta"):
        model = native_model(n_id,recipe["model"],recipe["variants"][variant])
    model.rcos,model.rsin = rotary_tables(320,model.d//recipe["model"]["heads"],"cpu")
    model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True,mmap=True)["model"],assign=True)
    return move_model(model,device,copy_ids=copy_ids)


def write_target(model, items, split, feed_ids, chunk_feeds, paths, prior_hashes=None):
    if set(paths)!=set(SCORE_KEYS) or len({p.parent for p in paths.values()})!=1:
        raise ValueError("Expected one destination containing the six encoder scores")
    parent = next(iter(paths.values())).parent
    parent.mkdir(parents=True,exist_ok=True)
    n = int(read_feeds(split)["M"].to_numpy()[feed_ids].sum(dtype=np.int64))
    cursor = 0
    row_sha = hashlib.sha256()
    with TemporaryDirectory(dir=parent) as temp:
        staged = {k:Path(temp)/p.name for k,p in paths.items()}
        buffers = {k:np.lib.format.open_memmap(p,mode="w+",dtype=np.float32,shape=(n,)) for k,p in staged.items()}
        for indices,values in chunks(model,items,split,feed_ids,chunk_feeds):
            stop = cursor + len(indices)
            if stop>n or any(v.shape!=(len(indices),) or not np.isfinite(v).all() for v in values.values()):
                raise ValueError(f"Invalid scores for {split} rows {cursor}..{stop}")
            row_sha.update(np.asarray(indices,dtype="<i8").tobytes())
            for k in SCORE_KEYS:
                buffers[k][cursor:stop] = values[k]
            cursor = stop
        if cursor != n:
            raise ValueError(f"Expected {n} scores, calculated {cursor}")
        for buf in buffers.values():
            buf.flush()
        del buf,buffers
        hashes = {k:digest(p) for k,p in staged.items()}
        publish=[]
        for k,dest in paths.items():
            if dest.exists():
                existing=digest(dest)
                if existing==hashes[k]:
                    continue
                if prior_hashes is None or existing!=prior_hashes.get(k):
                    raise ValueError(f"Different existing encoder scores at {dest}")
            publish.append(k)
        for k in publish:
            staged[k].replace(paths[k])
    return dict(rows=n,feeds=len(feed_ids),physical_feeds=chunk_feeds,upstream_chunk=chunk_feeds,
                encoder_token_budget=score.TOKEN_BUDGET,files=hashes,
                candidate_rows_sha256=row_sha.hexdigest(),
                feed_indices_sha256=hashlib.sha256(np.asarray(feed_ids,dtype="<i8").tobytes()).hexdigest())
