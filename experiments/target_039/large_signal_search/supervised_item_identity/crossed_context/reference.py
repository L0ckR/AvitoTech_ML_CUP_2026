"""Mean context across all admissible earlier displays of each exact official candidate ID."""
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import polars as pl
from scipy.stats import rankdata

from .fields import features,WIDTH,WORK
from ...sequential_transducer.data import ROOT as SLATES

HERE=Path(__file__).resolve().parent
TRAIN_ROSTER=Path("/tmp/avito-prospective-choices/inventory.json")


def grab(folder,field):
    return np.load(folder/f"{field}.npy",mmap_mode="r")


def hashfile(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def mapping(ids,dtype):
    index=np.full(int(ids.max())+1,-1,dtype)
    index[ids]=np.arange(len(ids),dtype=dtype)
    return index


def locate(index, values):
    return np.where((values>=0)&(values<len(index)),index[values.clip(0,len(index)-1)],-1)


def reducer():
    cpp=HERE/"aggregate.cpp"
    lib=WORK/f"aggregate-{hashfile(cpp)[:12]}.so"
    if not lib.exists():
        subprocess.run(["g++","-shared","-fPIC","-O3","-march=native",str(cpp),"-o",str(lib)],check=True)
    dll=ctypes.CDLL(str(lib))
    dll.add_rows.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*4
    dll.add_rows.restype=None
    return dll


def independently_replay(ids,den,mean,banned,before=None):
    rng=np.random.default_rng(155901)
    subsets=[ids[den==0],ids[(den>0)&(den<=2)],ids[(den>2)&(den<=10)],ids[(den>10)&(den<=100)]]
    chosen=np.sort(np.concatenate([rng.choice(a,6,replace=False) for a in subsets]))
    which=mapping(chosen,"i1");sums=np.zeros((len(chosen),WIDTH),"f8");cnt=np.zeros(len(chosen),"i4")
    roster=sorted(Path(v) for v in json.loads(TRAIN_ROSTER.read_text()).values())
    assert len(roster)==512
    raw_columns_read=0; raw_feeds_used=0
    for source in roster:
        d=pl.read_parquet(source,columns=["item_id","user_id"]+(["timestamp"] if before is not None else []))
        iid=d["item_id"].explode().to_numpy();num=d["item_id"].list.len().to_numpy().astype("i8");uids=d["user_id"].to_numpy()
        ends=num.cumsum();starts=ends-num
        jj=locate(which,iid); rr=np.flatnonzero(jj>=0); owners=np.searchsorted(ends,rr,side="right")
        keep=(uids[owners]>0)&~np.isin(uids[owners],banned)
        if before is not None: keep &= d["timestamp"].to_numpy()[owners] < before
        rr,owners=rr[keep],owners[keep]
        if not len(rr): continue
        raw_columns_read+=1
        rows,idx=np.unique(owners,return_inverse=True)
        vals=pl.read_parquet(source,columns=[f"f{k}" for k in range(1,6)])[rows]
        raw_feeds_used+=len(rows)
        for i,feed in enumerate(vals.iter_rows()):
            x=np.asarray(feed,dtype="f4").T
            assert len(x)==num[rows[i]]
            ranks=(rankdata(x.astype("f8"),axis=0,method="average")/len(x)).astype("f4")
            targets=rr[idx==i]; z=targets-starts[rows[i]]
            f=features(x[z],ranks[z],np.full(len(z),len(x)))
            np.add.at(cnt,jj[targets],1);np.add.at(sums,jj[targets],f)
    ii=np.searchsorted(ids,chosen)
    np.testing.assert_array_equal(den[ii],cnt)
    new=(sums/np.maximum(cnt[:,None],1)).astype("f4")
    error=float(np.max(abs(new-mean[ii])))
    assert error<5e-6,error
    return dict(shards_checked=len(roster),shards_with_audited_item=raw_columns_read,
                eligible_raw_feeds=raw_feeds_used,exact_ids=len(chosen),occurrences=int(cnt.sum()),
                raw_id_degree=cnt.tolist(),chosen_id_sha256=hashlib.sha256(chosen.tobytes()).hexdigest(),
                mean_max_abs_delta=error)


def main():
    WORK.mkdir(parents=True,exist_ok=True)
    official=[p for split in ("val","test") for p in sorted((SLATES/split).glob("[0-9][0-9][0-9]"))]
    assert len(official)==128
    banned=np.unique(np.concatenate([grab(p,"uid") for p in official]));banned=banned[banned>0]
    ids=np.unique(np.concatenate([grab(p,"iid") for p in official]))
    index=mapping(ids,"i4")
    sums=np.zeros((len(ids),WIDTH),"f8");count=np.zeros(len(ids),"i4")
    dll=reducer();allowed_rows=0;hits=0;allowed_feeds=0;latest=0
    for k in range(512):
        p=SLATES/"train"/f"{k:03d}"
        uid,size,iid,ts=[grab(p,col) for col in ("uid","size","iid","timestamp")]
        ok=(uid>0)&~np.isin(uid,banned)
        allowed_feeds+=int(ok.sum());allowed_rows+=int(size[ok].sum()); latest=max(latest,int(ts[ok].max()))
        jj=locate(index,iid)
        use=np.flatnonzero((jj>=0)&np.repeat(ok,size))
        sz=np.repeat(size,size)[use]
        x=grab(p,"x")[use]
        ranks=grab(p,"rank2")[use].astype("f4")/(2*sz[:,None].astype("f4"))
        values=features(x,ranks,sz);ix=jj[use]
        assert np.isfinite(values).all()
        dll.add_rows(len(ix),ix.ctypes.data,values.ctypes.data,sums.ctypes.data,count.ctypes.data)
        hits+=len(ix)
        if (k+1)%128==0:print(k+1,hits,flush=True)
    assert int(count.sum())==hits and allowed_rows==234397712 and len(banned)==40956
    earliest=min(int(grab(p,"timestamp").min()) for p in official)
    assert latest<earliest
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        tmp=Path(temp)
        np.save(tmp/"ref-ids.npy",ids)
        np.save(tmp/"ref-n.npy",count)
        out=np.lib.format.open_memmap(tmp/"ref-mean.npy",mode="w+",dtype="f4",shape=sums.shape)
        for start in range(0,len(ids),65536):
            block=slice(start,start+65536)
            out[block]=sums[block]/np.maximum(1,count[block,None])
        out.flush()
        audit=independently_replay(ids,count,out,banned)
        del out
        files={}
        for f in tmp.glob("*.npy"):
            files[f.stem]=dict(shape=list(np.load(f,mmap_mode="r").shape),sha256=hashfile(f))
            f.replace(WORK/f.name)
    result=dict(raw_shards=512,queried_val_test_ids=len(ids),banned_known_buyers=len(banned),
                allowed_feeds=allowed_feeds,allowed_candidate_rows=allowed_rows,supported_occurrences=hits,
                counts={str(k):int((count>=k).sum()) for k in [1,2,5,10,100]},
                latest_allowed_training_timestamp=latest,earliest_val_or_test_timestamp=earliest,
                independent_raw_audit=audit,files=files)
    for dest in (HERE/"reference.json",WORK/"reference.json"):
        partial=dest.with_suffix(".partial");partial.write_text(json.dumps(result,indent=2)+"\n");partial.replace(dest)
    print(result,flush=True)


if __name__=="__main__":main()
