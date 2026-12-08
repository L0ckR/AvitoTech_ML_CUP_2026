"""Join native v9 tensors into one SplitData block for the original sampler and gather."""
import numpy as np
import torch

from ..v9_cpu import sources

FEED = ("M","H","user_emb","user0","dom")
CAND = ("c_emb","c_cat","c_f","c_tgt","c_pos","xt")
HIST = ("h_emb","h_cat","h_et","h_es")


def starts(lengths):
    return torch.cat([lengths.new_zeros(1), lengths.cumsum(0)[:-1]])


def native(fields):
    _, module, _, _ = sources()
    ds = module.SplitData.__new__(module.SplitData)
    for key, value in fields.items():
        setattr(ds, key, value)
    ds.M_np = ds.M.detach().cpu().numpy()
    ds.H_np = ds.H.detach().cpu().numpy()
    ds.max_hist = 256
    ds.n_hist = len(ds.h_emb)
    ds.n_cand = len(ds.c_emb)
    ds.n = len(ds.M)
    ds.device = ds.M.device
    ds.cand_off = starts(ds.M)
    ds.hist_off = starts(ds.H)
    ds.has_target = ds.has_pos = True
    ds.c_item = None
    return ds


def native_bytes(ds):
    return sum(v.numel()*v.element_size() for v in vars(ds).values() if isinstance(v,torch.Tensor))


def concatenate(parts):
    """Pack train shards in their supplied order. Input and output share no indexing assumptions."""
    if not parts:
        raise ValueError("Empty group")
    combined_rows = sum(len(ds.table) for ds in parts)
    device = parts[0].device
    for ds in parts:
        if (ds.device != device or not ds.has_pos or not ds.has_target or ds.dom is None or ds.xt is None
                or ds.max_hist != 256 or ds.c_item is not None or getattr(ds,"xe",None) is not None):
            raise ValueError("Expected matching source v9 training tensors")
        for key in ("c_emb","h_emb"):
            if combined_rows > torch.iinfo(getattr(ds,key).dtype).max:
                raise ValueError("Grouped embeddings overflow native integer index type")
    if len(parts) == 1:
        return parts[0]
    fields = {key:torch.cat([getattr(ds,key) for ds in parts]) for key in (*FEED,*CAND,*HIST,"table")
              if key not in ("c_emb","h_emb")}
    offsets = np.r_[0,np.cumsum([len(p.table) for p in parts])[:-1]]
    for key in ("c_emb","h_emb"):
        aligned = []
        for ds, offset in zip(parts, offsets, strict=True):
            ids = getattr(ds, key)
            aligned.append(torch.where(ids<0, ids, ids+int(offset)))
        fields[key] = torch.cat(aligned)
    return native(fields)


def select(ds, rows):
    """Compact a fixed benchmark subset after the unmodified full-slate features are constructed."""
    def slots(offset, length):
        off, n = offset.numpy()[rows], length.numpy()[rows]
        return np.repeat(off - np.r_[0,n.cumsum()[:-1]], n) + np.arange(n.sum())
    candidate = slots(ds.cand_off, ds.M)
    history = slots(ds.hist_off, ds.H)
    fields = {key:getattr(ds,key)[rows] for key in FEED}
    fields.update({key:getattr(ds,key)[candidate] for key in CAND})
    fields.update({key:getattr(ds,key)[history] for key in HIST})
    vector_ids = torch.cat([fields["c_emb"], fields["h_emb"]])
    present = torch.unique(vector_ids[vector_ids>=0], sorted=True)
    if not len(present):
        present = torch.zeros(1,dtype=vector_ids.dtype)
    fields["table"] = ds.table[present.long()]
    for key in ("c_emb","h_emb"):
        local = fields[key]
        fields[key] = torch.where(local<0, local, torch.searchsorted(present, local).to(local.dtype))
    return fields, candidate


def check_fields(left, right):
    """Check values, masks, and every available event, allowing padding payloads to differ."""
    if left.keys() != right.keys():
        raise ValueError("Batch schema differs")
    for key in left:
        if key in ("fidx","ci"):
            continue
        a, b = left[key], right[key]
        # The author gathers category/source/type from hist_off on padded events.
        # At H=0 it may refer to the next feed, even though hmask and hemb_ok are false.
        if key in ("hcat","het","hes"):
            a, b = a[left["hmask"]], b[right["hmask"]]
        torch.testing.assert_close(a,b,rtol=0,atol=0,msg=lambda message:f"{key}: {message}")
