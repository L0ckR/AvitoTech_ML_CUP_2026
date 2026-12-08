"""Independent item-choice replay, global optimality certificate, and coordinate refits."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

ROOT=Path("/tmp/avito-supervised-item-identity")
HERE=Path(__file__).resolve().parent
D=64


def read(folder,name):
    return np.load(folder/(name+".npy"),mmap_mode="r")


def h(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def look(table):
    result=np.full(int(table.max())+1,-1,np.int32)
    result[table]=np.arange(len(table),dtype="i4")
    return result


def dense(table,keys):
    return np.where((keys>=0)&(keys<len(table)),table[keys.clip(0,len(table)-1)],-1)


class CPU:
    def __init__(self,phase):
        self.folder=ROOT/phase
        for name in ("item","audience","mean","projection","bias","personal","sham","npos"):
            setattr(self,name,read(self.folder,name))
        self.lut=look(self.item)
        self.model=json.loads((self.folder/"model.json").read_text())

    def queries(self,user):
        u=user.astype("f8")
        norm=np.sqrt(np.sum(u*u,axis=-1)).clip(1)
        return (u/norm[:,None]-self.mean.astype("f8"))@self.projection.astype("f8")

    def values(self,z,raw):
        ix=dense(self.lut,raw)
        b=np.zeros(len(raw),"f8");out=np.zeros((len(raw),2),"f8")
        seen=np.flatnonzero(ix>=0)
        b[seen]=self.bias[ix[seen]]
        active=seen[self.npos[ix[seen]]>0]; j=ix[active]
        centered=z[active]-self.audience[j].astype("f8")
        for c,key in enumerate([j,self.sham[j]]):
            out[active,c]=np.sum(centered*self.personal[key],axis=1)
        return b,out[:,0],out[:,1],ix


def sample_replay(cpu,phase):
    from ..model import Scorer
    saved=Scorer(ROOT,phase)
    ctx,pos,neg,users=[read(ROOT,k) for k in ("ctx","pos","neg","user")]
    rng=np.random.default_rng(832119)
    s=np.sort(rng.choice(len(pos),16384,replace=False))
    raw=users[ctx[s]];z=cpu.queries(raw)
    res=[]
    delta=[]
    for ii in (pos[s],neg[s]):
        x=cpu.values(z,ii);y=saved.many(raw,ii)
        res.append(x)
        delta.append([float(np.max(abs(x[k]-y[k]))) for k in range(3)])
    out=dict(rows=len(s),max_cpu_vs_scorer_each_role=delta)
    assert np.max(delta)<2e-5
    if phase=="early":
        with np.load(ROOT/"source-holdout.npz") as f:
            hold=f["row"];gold=[f[k] for k in ("db","dp","ds")]
        maximum=np.zeros(3)
        for a in range(0,len(hold),16384):
            sel=hold[a:a+16384];zz=cpu.queries(users[ctx[sel]])
            ps=cpu.values(zz,pos[sel]);ns=cpu.values(zz,neg[sel])
            maximum=np.maximum(maximum,[max(abs(ps[k]-ns[k]-gold[k][a:a+len(sel)])) for k in range(3)])
        out.update(all_held_pairs=len(hold),max_difference_vs_held_export=maximum.tolist())
        assert max(maximum)<2e-5
    return out


def raw_val(cpu):
    # Read original parquet and the finished export. No target column is read.
    expected=pl.read_parquet(ROOT/"values-val.parquet").sort("feed_id","item_id")
    positive_raw=read(ROOT,"all_positive_item");degree=read(ROOT,"all_positive_degree")
    degree_map=np.zeros(int(positive_raw.max())+1,"i4");degree_map[positive_raw]=degree
    blocks=[]
    counts=np.zeros(4,dtype="i8")
    for path in sorted(Path("/tmp/avito-model-plan/real_val/impressions").glob("*.parquet")):
        d=pl.read_parquet(path,columns=["feed_id","item_id","user_embedding"])
        sz=d["item_id"].list.len().to_numpy(); ii=d["item_id"].explode().to_numpy()
        uu=d["user_embedding"].explode().to_numpy().reshape(-1,128)
        q=cpu.queries(uu); owner=np.repeat(np.arange(len(q)),sz); b,r,s,ix=cpu.values(q[owner],ii)
        n=np.where((ii>=0)&(ii<len(degree_map)),degree_map[ii.clip(0,len(degree_map)-1)],0)
        masks=[(ix>=0)&(n>0),(ix>=0)&(n==0),(ix<0)&(n>0),(ix<0)&(n==0)]
        counts += [g.sum() for g in masks]
        for flag in masks[1:]: assert (r[flag]==0).all() and (s[flag]==0).all()
        assert (b[ix<0]==0).all()
        blocks.append(pl.DataFrame(dict(feed_id=np.repeat(d["feed_id"],sz),item_id=ii,b=b,r=r,s=s,n=n)))
    result=pl.concat(blocks).sort("feed_id","item_id")
    assert result.select("feed_id","item_id").equals(expected.select("feed_id","item_id"))
    discrepancies={}
    for name,col in [("popularity","b"),("personal","r"),("sham","s"),("npos","n")]:
        differences=np.abs(result[col].to_numpy()-expected[name].to_numpy())
        discrepancies[name]=dict(maximum=float(differences.max()),mean=float(differences.mean()))
        assert differences.max()<2e-5
    return dict(rows=len(result),raw_shards=len(blocks),coverage_active_zero_prior_only_unseen=counts.tolist(),
                max_mean_error=discrepancies,original_export_sha256=h(ROOT/"values-val.parquet"))


def native():
    src=HERE/"gradient.cpp";lib=ROOT/f"objective-audit-{h(src)[:12]}.so"
    if not lib.exists():
        subprocess.run(["g++","-O3","-march=native","-fPIC","-shared",str(src),"-o",str(lib)],check=True)
    dll=ctypes.CDLL(str(lib));ptr=ctypes.c_void_p
    dll.evaluate.argtypes=[ctypes.c_int64,ctypes.c_int32]+[ptr]*14
    dll.evaluate.restype=None
    return dll


def coordinate(cpu,p,n,c,x,q,alpha,degree,gpres):
    active=cpu.npos>0
    sample=[]; groups={}
    rng=np.random.default_rng(129887)
    for a,b in [(1,2),(2,5),(5,20),(20,100),(100,500),(500,10000000)]:
        candidates=np.flatnonzero((degree>=a)&(degree<b)&active)
        if not len(candidates):continue
        sel=rng.choice(candidates,min(5,len(candidates)),replace=False)
        groups[f"{a}:{b}"]=len(sel);sample.extend(sel)
    sample.extend(np.argsort(degree)[-3:]);sample.extend(np.argsort(gpres)[-3:])
    result=[]
    for idx in np.unique(sample):
        if not active[idx]:continue
        at=np.flatnonzero((p==idx)|(n==idx)); pp=p[at];nn=n[at]; zz=q[c[at]].astype("f8")
        sp=zz-cpu.audience[pp].astype("f8"); sn=zz-cpu.audience[nn].astype("f8")
        w=cpu.personal[idx].astype("f8")
        columns=np.where((pp==idx)[:,None],sp,-sn)
        offset=x[at].astype("f8")@alpha+cpu.bias[pp].astype("f8")-cpu.bias[nn].astype("f8")
        other=np.where(pp==idx,-np.sum(sn*cpu.personal[nn],axis=1),
                                 np.sum(sp*cpu.personal[pp],axis=1))
        def eval_beta(beta):
            zz=offset+other+columns@beta
            return np.logaddexp(0,-zz).sum()+16*(beta@beta), 32*beta-columns.T@expit(-zz)
        curr,grad=eval_beta(w)
        np.testing.assert_allclose(np.linalg.norm(grad)**2,gpres[idx],rtol=2e-5,atol=1e-10)
        direction=rng.normal(size=D);direction/=np.linalg.norm(direction)
        eps=1e-5
        fd=(eval_beta(w+eps*direction)[0]-eval_beta(w-eps*direction)[0])/(2*eps)
        np.testing.assert_allclose(fd,direction@grad,rtol=2e-5,atol=1e-6)
        fitted=minimize(eval_beta,w,jac=True,method="L-BFGS-B",options=dict(ftol=1e-15,gtol=1e-9,maxiter=300))
        loss_gap=max(0.,curr-fitted.fun)
        result.append(dict(raw_item=int(cpu.item[idx]),appearances=len(at),gradient_norm=float(np.linalg.norm(grad)),
                           real_gradient_direction_check_error=float(abs(fd-direction@grad)),
                           conditional_loss_gap=loss_gap,conditional_gap_per_appearance=loss_gap/len(at),
                           coefficient_l2_gap=float(np.linalg.norm(w-fitted.x)),opt_converged=bool(fitted.success)))
    return dict(strata=groups,details=result,max_loss_gap_per_appearance=max(r["conditional_gap_per_appearance"] for r in result),
                median_loss_gap_per_appearance=float(np.median([r["conditional_gap_per_appearance"] for r in result])))


def convergence(cpu):
    rows=read(cpu.folder,"fitrows")
    p,n=[np.ascontiguousarray(cpu.lut[read(ROOT,tag)[rows]],dtype="i4") for tag in ("pos","neg")]
    assert (p>=0).all() and (n>=0).all()
    count=np.bincount(p,minlength=len(cpu.item))+np.bincount(n,minlength=len(cpu.item))
    c=np.ascontiguousarray(read(ROOT,"ctx")[rows],dtype="i4")
    x=np.ascontiguousarray(read(ROOT,"nuisance")[rows],dtype="f4")
    alpha=np.array(cpu.model["nuisance"],dtype="f8")
    user=read(ROOT,"user");q=np.empty((len(user),D),dtype="f4")
    max_query_error=0.
    for a in range(0,len(user),49152):
        batch=user[a:a+49152].astype("f4")
        # Use the documented training arithmetic for the optimality bound. Independently
        # re-evaluate the same projection in double precision and disclose its deviation.
        normalized=batch/np.maximum(1.,np.linalg.norm(batch,axis=-1,keepdims=True))
        q[a:a+len(batch)]=(normalized-cpu.mean)@cpu.projection
        max_query_error=max(max_query_error,float(abs(q[a:a+len(batch)]-cpu.queries(batch)).max()))
    assert max_query_error<2e-5
    m=np.ascontiguousarray(cpu.audience,dtype="f4")
    grad=np.zeros(cpu.personal.shape,dtype="f8")
    gb=np.zeros(len(cpu.item),dtype="f8");gt=np.zeros(len(alpha),dtype="f8");loss=np.zeros(2,dtype="f8")
    arguments=(p,n,c,q,x,alpha,cpu.bias,m,cpu.personal,cpu.npos,grad,gb,gt,loss)
    dll=native()
    dll.evaluate(len(c),len(alpha),*[a.ctypes.data for a in arguments])
    gb+=4*cpu.bias.astype("f8");gt+=alpha
    pres=np.empty(len(cpu.item),"f8");vnorm=0.
    for a in range(0,len(grad),65536):
        block=slice(a,a+65536)
        v=cpu.personal[block].astype("f8")
        grad[block]+=32*v
        assert np.all(v[cpu.npos[block]==0]==0)
        pres[block]=np.einsum("ij,ij->i",grad[block],grad[block])
        vnorm+=np.einsum("ij,ij->",v,v)
    nrows=len(rows);bias=cpu.bias.astype("f8")
    risk_b=(loss[0]+2*(bias@bias)+.5*(alpha@alpha))/nrows
    risk_p=(loss[1]+16*vnorm)/nrows
    upper_b=(np.sum(gb**2)/8+np.sum(gt**2)/2)/nrows
    upper_p=pres.sum()/64/nrows
    assert risk_p <= cpu.model["personal_objective"][0] and risk_b <= cpu.model["bias_objective"][0]
    ks=np.argsort(pres)[::-1];top=pres[ks].cumsum()/pres.sum()
    out=dict(pairs=nrows,max_f64_vs_original_training_query=max_query_error,independent_final_mean_penalized_loss=dict(bias=risk_b,personal=risk_p),
        maximum_possible_reduction_mean_loss=dict(bias_fixed_design=upper_b,personal_given_frozen_bias=upper_p),
        objective_at_zero_personal=cpu.model["personal_objective"][0],last_extrapolated_recorded_personal=cpu.model["personal_objective"][-1],
        fraction_realized_reduction_left_upper=float(upper_p/(cpu.model["personal_objective"][0]-risk_p)),
        residual_squared_gradient_share_top_items={str(k):float(top[k-1]) for k in [1,10,100,1000]},
        max_active_gradient_norm=float(np.sqrt(pres.max())),raw_item_max_gradient=int(cpu.item[ks[0]]))
    del m,grad
    out["conditional_lbfgs"]=coordinate(cpu,p,n,c,x,q,alpha,count,pres)
    return out


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--phase",choices=["early","full"]);args=parser.parse_args()
    cpu=CPU(args.phase)
    report=dict(phase=args.phase,saved_sha256_consistent={k:h(cpu.folder/(k+".npy"))==v for k,v in cpu.model["sha256"].items()})
    assert all(report["saved_sha256_consistent"].values())
    report["score_replay"]=sample_replay(cpu,args.phase)
    if args.phase=="full":report["val"]=raw_val(cpu)
    report["optimization"]=convergence(cpu)
    path=HERE/f"check-{args.phase}.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(args.phase,report["score_replay"],{k:v for k,v in report["optimization"].items() if k!="conditional_lbfgs"},
          report["optimization"]["conditional_lbfgs"]["max_loss_gap_per_appearance"],flush=True)


if __name__=="__main__":main()
