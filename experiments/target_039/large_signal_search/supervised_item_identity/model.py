"""Conditional choice for exact IDs, with separate item popularity and buyer preference."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit

from ..sequential_transducer.data import Shard, parts, vectors

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-supervised-item-identity")
WIDTH = 64
SEED = 99173
BIAS_PENALTY = 4.
PERSONAL_PENALTY = 32.
BATCH = 49152


def read(folder, name):
    return np.load(folder / f"{name}.npy", mmap_mode="r")


def save_json(path, info):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def index_of(sorted_ids, some_ids):
    index = np.searchsorted(sorted_ids, some_ids)
    np.clip(index, 0, len(sorted_ids) - 1, out=index)
    return index, sorted_ids[index] == some_ids


def normalize(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.maximum(1., np.linalg.norm(v, axis=-1, keepdims=True))


def nuisance():
    """Antisymmetric context offsets for the actually shown positive/negative pair."""
    bank = vectors("train")
    pos, neg = (read(WORK, k) for k in ("pidx", "nidx"))
    ctx, users, size = (read(WORK, k) for k in ("ctx", "user", "size"))
    pp, pn, xd = (read(WORK, k) for k in ("ipos", "ineg", "xdiff"))
    path = WORK / "nuisance.npy"
    tmp = path.with_suffix(".partial")
    values = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=(len(ctx), 11))
    for start in range(0, len(ctx), BATCH):
        part = slice(start, start+BATCH)
        buyer = normalize(users[ctx[part]])
        def preference(idx):
            v = normalize(bank[np.maximum(idx, 0)])
            score = np.einsum("ij,ij->i", v, buyer)
            return np.where(idx >= 0, score, 0.)
        p, n = pp[part].astype("f4"), pn[part].astype("f4")
        diff = np.stack((np.log1p(p)-np.log1p(n),
                         1/np.log2(p+2)-1/np.log2(n+2),
                         (p-n)/size[ctx[part]],
                         (p < 3).astype("f4")-(n < 3).astype("f4"),
                         (p < 10).astype("f4")-(n < 10).astype("f4"),
                         8*(preference(pos[part])-preference(neg[part]))), axis=1)
        values[part] = np.column_stack((xd[part].astype("f4")*4, diff))
    assert np.isfinite(values).all()
    values.flush()
    tmp.replace(path)
    print("nuisance offsets", values.shape, flush=True)


def gpu(a):
    import torch
    return torch.as_tensor(np.array(a, order="C", copy=True), device="cuda")


def category_and_sham(p, n, pair_cat, degree, chosen, exposure, npos):
    """Derange vectors within category and comparable support in train."""
    def bins(a):
        a = np.asarray(a, dtype="int64")
        return np.where(a < 5, a, 3 + np.floor(np.log2(np.maximum(a, 1))).astype(int))
    category = np.full(len(degree), -1, "i2")
    category[p] = pair_cat
    category[n] = pair_cat
    assert (category >= 0).all()
    strata = np.stack((category, bins(npos), bins(chosen), bins(degree-chosen),
                       np.floor(np.log2(np.maximum(exposure,1))).astype(int)),axis=1)
    rng = np.random.default_rng(SEED)
    order = np.lexsort((rng.random(len(degree)), *strata.T[::-1]))
    change = np.flatnonzero(np.any(strata[order[1:]] != strata[order[:-1]],axis=1)) + 1
    starts = np.r_[0,change]
    ends = np.r_[change,len(order)]
    donor = np.empty(len(order), dtype="i4")
    donor[order] = np.roll(order, -1)
    donor[order[ends-1]] = order[starts]
    assert np.array_equal(strata, strata[donor]) and len(np.unique(donor))==len(donor)
    return donor


def solve(phase):
    import torch
    from torch.nn import functional as F
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = WORK / phase
    ids, rows = (read(folder,k) for k in ("item","fitrows"))
    fitp, seenp = index_of(ids, read(WORK,"pos")[rows])
    fitn, seenn = index_of(ids, read(WORK,"neg")[rows])
    assert seenp.all() and seenn.all() and np.all(fitp != fitn)
    chosen = np.bincount(fitp,minlength=len(ids))
    degree = chosen + np.bincount(fitn,minlength=len(ids))
    donor = category_and_sham(fitp,fitn,read(WORK,"cat")[rows],degree,chosen,
                              read(folder,"exposure"),read(folder,"npos"))
    np.save(folder/"sham.npy",donor)
    p, n = gpu(fitp.astype("i4")), gpu(fitn.astype("i4"))
    c = gpu(read(WORK,"ctx")[rows])
    x = gpu(read(WORK,"nuisance")[rows])
    reg = BIAS_PENALTY
    bias = torch.zeros(len(ids),device="cuda")
    theta = torch.zeros(x.shape[1], device="cuda")
    eye = torch.eye(len(theta), device="cuda")
    bias_risk = []
    for epoch in range(20):
        logit = x @ theta + bias[p] - bias[n]
        r = torch.sigmoid(-logit)
        curvature = r*(1-r)
        risk = F.softplus(-logit).mean() + (.5*reg*bias.square().sum()+.5*theta.square().sum())/len(p)
        bias_risk.append(float(risk))
        g = reg*bias
        g.index_add_(0,p,-r)
        g.index_add_(0,n,r)
        diag = torch.full_like(bias,reg)
        diag.index_add_(0,p,curvature)
        diag.index_add_(0,n,curvature)
        # Alternate the item and shared nuisance updates to avoid coupled Newton overshoot.
        bias -= .75*g/diag
        logit = x @ theta + bias[p] - bias[n]
        r = torch.sigmoid(-logit)
        xtw = x.T * (r*(1-r))
        theta += .8*torch.linalg.solve(xtw@x + eye, x.T@r - theta)
    offset = x@theta + bias[p] - bias[n]
    del x, xtw
    np.save(folder/"bias.npy",bias.cpu().numpy())
    mean, proj = (read(folder,k) for k in ("mean","projection"))
    user = read(WORK,"user")
    q = torch.empty((len(user),WIDTH),device="cuda")
    for a in range(0,len(user),BATCH):
        q[a:a+BATCH] = gpu((normalize(user[a:a+BATCH])-mean)@proj)
    m = gpu(read(folder,"audience"))
    if m.dtype not in (torch.float16,torch.float32): raise ValueError(m.dtype)
    active = gpu(np.asarray(read(folder,"npos"))>0)
    freq = torch.zeros(len(ids),device="cuda")
    batches = [slice(a,a+BATCH) for a in range(0,len(rows),BATCH)]
    for part in batches:
        z = q[c[part]]
        for indices in (p[part],n[part]):
            gap = z-m[indices].float()
            freq.index_add_(0,indices,.5*gap.square().sum(1))
    # Per-item Lipschitz bound for the joint pair loss: (a-b)^2 <= 2*a^2+2*b^2.
    inv_bound = (freq+PERSONAL_PENALTY).reciprocal_().mul_(active)
    old = torch.zeros((len(ids),WIDTH),device="cuda")
    point = old.clone()
    t = 1.
    history = []
    for epoch in range(25):
        grad = PERSONAL_PENALTY*point
        total = torch.zeros((),device="cuda")
        for part in batches:
            pp, nn = p[part], n[part]
            z = q[c[part]]
            zp, zn = z-m[pp].float(), z-m[nn].float()
            s = offset[part]+(point[pp]*zp).sum(1)-(point[nn]*zn).sum(1)
            total += F.softplus(-s).sum()
            r = torch.sigmoid(-s)[:,None]
            grad.index_add_(0,pp,-r*zp)
            grad.index_add_(0,nn,r*zn)
        risk = (total+.5*PERSONAL_PENALTY*torch.linalg.vector_norm(point).square())/len(rows)
        history.append(float(risk))
        grad.mul_(inv_bound[:,None])
        current = point.sub_(grad)
        del grad
        t_next = (1+(1+4*t*t)**.5)/2
        momentum = (t-1)/t_next
        # Reuse the previous buffer to hold the extrapolated point.
        old.mul_(-momentum).add_(current,alpha=1+momentum)
        old,point = current,old
        t = t_next
        if epoch in (0,4,12,24):
            print(phase,"personal",epoch+1,history[-1],flush=True)
    vectors_id = old.detach()
    assert torch.isfinite(vectors_id).all() and history[-1]<history[0] and bias_risk[-1]<bias_risk[0]
    np.save(folder/"personal.npy",vectors_id.cpu().numpy())
    card = dict(phase=phase,training_pairs=len(rows),unique_items=len(ids),
                active_items=int(active.sum()),dimension=WIDTH,seed=SEED,
                ridge_item_intercept=BIAS_PENALTY,ridge_personal=PERSONAL_PENALTY,
                nuisance=theta.cpu().tolist(),bias_objective=bias_risk,personal_objective=history,
                changed_sham_fraction=float(np.mean(donor!=np.arange(len(ids)))),
                changed_sham_fraction_active=float(np.mean(donor[np.asarray(read(folder,"npos"))>0]
                   != np.flatnonzero(np.asarray(read(folder,"npos"))>0))),
                max_cuda_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                sha256={name:digest(folder/(name+".npy"))
                        for name in ("item","bias","personal","sham","projection","mean","audience","npos")})
    save_json(folder/"model.json",card)
    save_json(HERE/f"training-{phase}.json",card)


class Scorer:
    def __init__(self, work, phase):
        self.work, self.phase = Path(work), phase
        self.folder = self.work/phase
        for name in ("item","mean","projection","audience","bias","personal","sham","npos"):
            setattr(self,name,read(self.folder,name))
        assert (self.folder/"model.json").is_file()
        if phase=="full":
            self.pos_ids = read(self.work,"all_positive_item")
            self.pos_degree = read(self.work,"all_positive_degree")

    def project(self, users):
        return (normalize(users)-self.mean)@self.projection

    def projected(self,z, ids):
        ix, ok = index_of(self.item, ids)
        b = np.where(ok,self.bias[ix],0.).astype("f4")
        npos = np.where(ok,self.npos[ix],0).astype("i4")
        if self.phase=="full":
            j,h = index_of(self.pos_ids,ids)
            npos = np.where(h,self.pos_degree[j],0).astype("i4")
        ok &= npos>0
        real,sham = np.zeros(len(ids),"f4"),np.zeros(len(ids),"f4")
        if ok.any():
            j = ix[ok]
            centered=z[ok]-self.audience[j].astype("f4")
            real[ok] = np.einsum("ij,ij->i",centered,self.personal[j])
            sham[ok] = np.einsum("ij,ij->i",centered,self.personal[self.sham[j]])
        return b,real,sham,npos

    def many(self,users,ids):
        return self.projected(self.project(users),np.asarray(ids))


def export(phase, split):
    scorer = Scorer(WORK,phase)
    if split=="source":
        rows=read(WORK,"holdrows")
        c,p,n=(read(WORK,k) for k in ("ctx","pos","neg"))
        buyers=read(WORK,"user")
        result={k:[] for k in ("db","dp","ds")}
        for a in range(0,len(rows),BATCH):
            rr=rows[a:a+BATCH]
            z=scorer.project(buyers[c[rr]])
            one=scorer.projected(z,p[rr])
            two=scorer.projected(z,n[rr])
            for k,v,w in zip(result,one,two):
                result[k].append(v-w)
        np.savez(WORK/"holdout-partial.npz",row=rows,**{k:np.concatenate(v) for k,v in result.items()})
        (WORK/"holdout-partial.npz").replace(WORK/"source-holdout.npz")
        print("source holdout",len(rows),flush=True)
        return
    chunks=[]
    for part in parts(split):
        s=Shard(split,part)
        ctx=np.repeat(np.arange(len(s)),s.size)
        z=scorer.project(s.user)
        values=[[] for _ in range(4)]
        for a in range(0,len(ctx),BATCH):
            r=slice(a,a+BATCH)
            for col,v in zip(values,scorer.projected(z[ctx[r]],s.iid[r])):
                col.append(v)
        chunks.append(pl.DataFrame(dict(feed_id=np.repeat(s.feed,s.size),item_id=s.iid,
                      **dict(zip(("popularity","personal","sham","npos"),(np.concatenate(v) for v in values))))))
    df=pl.concat(chunks).sort("feed_id","item_id")
    assert df.select(pl.struct("feed_id","item_id").n_unique()).item()==len(df)
    assert all(df[k].is_finite().all() for k in ("popularity","personal","sham"))
    path=WORK/f"values-{split}.parquet"
    df.write_parquet(path.with_suffix(".partial"))
    path.with_suffix(".partial").replace(path)
    print(split,len(df),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("nuisance","solve","export"))
    p.add_argument("--phase",choices=("early","full"),default="full")
    p.add_argument("--split",choices=("source","val","test"),default="val")
    args=p.parse_args()
    if args.action=="nuisance": nuisance()
    elif args.action=="solve": solve(args.phase)
    else: export(args.phase,args.split)
