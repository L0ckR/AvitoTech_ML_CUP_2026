"""Cache Hivaze's capped earlier-Moscow-day train impressions, in native candidate order."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
from tempfile import NamedTemporaryFile
import time

import numpy as np
import polars as pl

from ...sequential_transducer.data import ROOT

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-retrieved-history-ranker/popularity-light/exposure")
CAP = 50
WIDTH = 111319564
NSHARDS = {"train":512, "val":64, "test":64}
SIZES = {"train":246745836, "val":1389971, "test":2904806}
AUTHOR_ZERO = {"train":0.3171720758035406, "val":0.34566332678883227, "test":0.4618184484609299}
AUTHOR_CAP = {"train":0.14257719429153812, "val":0.11413259701101677, "test":0.08959290224545116}
ALGORITHM = "earlier-moscow-day-train-impressions-cap50-v1"


def _files(split, part):
    if split not in NSHARDS or part not in range(NSHARDS[split]):
        raise ValueError((split,part))
    return (WORK/split/f"{part:03d}.parquet", WORK/split/f"{part:03d}.json")


def _hash(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


def _file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def _commit_json(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"Previous immutable record differs: {path}")
        return
    with NamedTemporaryFile(mode="w", dir=path.parent) as tmp:
        json.dump(data,tmp,indent=2,allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name,path)


def ready(split, part):
    """Lightweight commit marker. Writers publish the verified data file before its JSON receipt."""
    file, receipt = _files(split,part)
    return receipt.is_file() and file.is_file()


def path(split, part):
    return _files(split,part)[0]


def metadata(split, part):
    _, card = _files(split,part)
    m = json.loads(card.read_text())
    if (m["split"],m["part"],m["algorithm"]) != (split,part,ALGORITHM):
        raise ValueError(f"Wrong exposure manifest {card}")
    return m


def sha(split, part):
    """SHA-256 of the original, decompressed raw UInt8 candidate vector."""
    m = metadata(split,part)
    if coordinates(native(split,part)) != m["native_keys_sha256"]:
        raise ValueError(f"Candidate IDs, offsets or timestamps changed: {split}-{part}")
    if _file_sha(path(split,part)) != m["parquet_sha256"]:
        raise ValueError(f"Exposure file changed: {split}-{part}")
    return m["uint8_sha256"]


def read(split, part):
    """Checked 1D native-order UInt8 array of min(50, earlier train impressions)."""
    path,_ = _files(split,part)
    m = metadata(split,part)
    if coordinates(native(split,part)) != m["native_keys_sha256"]:
        raise ValueError(f"Candidate IDs, offsets or timestamps changed: {split}-{part}")
    if _file_sha(path) != m["parquet_sha256"]:
        raise ValueError(f"Corrupt archive: {path}")
    frame = pl.read_parquet(path,parallel="none")
    if frame.schema != {"capped_train_impressions":pl.UInt8} or frame.null_count().item() or len(frame)!=m["rows"]:
        raise ValueError(f"Wrong exposure column or size: {path}")
    out = frame.to_series().to_numpy()
    if out.max(initial=0) > CAP or _hash(out) != m["uint8_sha256"]:
        raise ValueError(f"Wrong reconstructed exposure count: {path}")
    return out


def native(split,part):
    root = ROOT/split/f"{part:03d}"
    feed,ts,off,iid = (np.load(root/f"{k}.npy",mmap_mode="r") for k in ("feed","timestamp","offset","iid"))
    if (feed.dtype.kind not in "iu" or ts.dtype.kind not in "iu" or iid.dtype.kind not in "iu"
            or len(feed)!=len(ts) or len(off)!=len(feed)+1 or off[0]!=0 or off[-1]!=len(iid)
            or np.any(np.diff(off)<=0) or iid.min()<=0 or iid.max()>=WIDTH):
        raise ValueError("Invalid native candidate IDs, timestamps or offsets")
    return feed, ts, off, iid


def coordinates(shard):
    h=hashlib.sha256()
    for a in shard:
        h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.hexdigest()


def moscow_day(stamps):
    # The source timestamps are int32, the addition and calendar division must be int64.
    return (np.asarray(stamps,dtype=np.int64)+10800)//86400


def _calendar():
    days = set()
    for i in range(NSHARDS["train"]):
        ts = np.load(ROOT/"train"/f"{i:03d}"/"timestamp.npy",mmap_mode="r")
        days.update(moscow_day(ts))
    result = np.array(sorted(days),np.int64)
    if len(result)!=14 or result[0]!=20702 or result[-1]!=20716:
        raise ValueError(f"Unexpected source dates: {result}")
    return result


def _histogram(days):
    # One byte per (observed calendar day,item ID). Only shard-sized codes are sorted.
    daily = np.zeros((len(days),WIDTH),dtype=np.uint8)
    native_hashes=[]
    seen=0
    for k in range(NSHARDS["train"]):
        sh=native("train",k)
        feed,ts,off,iid=sh
        native_hashes.append(coordinates(sh))
        row_day=np.repeat(np.searchsorted(days,moscow_day(ts)),np.diff(off))
        joint=row_day.astype("i8")*WIDTH+iid
        ids,n=np.unique(joint,return_counts=True)
        bins=daily.reshape(-1)
        # Both operands are already <=50, so the UInt8 addition cannot overflow.
        bins[ids]=np.minimum(bins[ids]+np.minimum(n,CAP).astype("u1"),CAP)
        seen+=len(iid)
    if seen!=SIZES["train"]:
        raise ValueError("Incomplete causal exposure corpus")
    for i in range(1,len(days)):
        np.add(daily[i],daily[i-1],out=daily[i])
        np.minimum(daily[i],CAP,out=daily[i])
    return daily,native_hashes


def _write(split,part,daily,days,source_sha,native_hashes):
    path,card=_files(split,part)
    path.parent.mkdir(exist_ok=True)
    sh=native(split,part)
    feed,ts,off,iid=sh
    key_hash=coordinates(sh)
    if split=="train" and key_hash!=native_hashes[part]:
        raise ValueError("Native source changed after histogram construction")
    query_days=moscow_day(ts)
    if split=="train":
        # Index -1 designates the first source day: explicitly initialize those rows to zero.
        j=np.repeat(np.searchsorted(days,query_days,side="left")-1,np.diff(off))
        arr=np.zeros(len(iid),dtype=np.uint8)
        keep=j>=0
        arr[keep]=daily[j[keep],iid[keep]]
        zeros_first=int((~keep).sum())
        assert (~arr[~keep].astype(bool)).all()
    else:
        if np.min(query_days)<=days[-1]:
            raise ValueError("Official holdout query predates completion of train")
        arr=daily[-1,iid]
        zeros_first=0
    h=np.bincount(arr,minlength=CAP+1)
    if card.exists():
        np.testing.assert_array_equal(arr,read(split,part))
        m=metadata(split,part)
        if key_hash!=m["native_keys_sha256"] or source_sha!=m["train_roster_sha256"]:
            raise ValueError("Existing exposure manifest has different native keys")
        return h,zeros_first
    with NamedTemporaryFile(dir=path.parent,suffix=".parquet") as tmp:
        pl.DataFrame({"capped_train_impressions":arr}).write_parquet(tmp.name,compression="zstd",compression_level=2,
                                                                    statistics=False)
        if path.exists():
            if _file_sha(path)!=_file_sha(Path(tmp.name)):
                raise ValueError("Orphan parquet differs from recomputation")
        else:
            os.link(tmp.name,path)
    _commit_json(card,dict(algorithm=ALGORITHM,split=split,part=part,rows=len(iid),feeds=len(feed),
                           parquet_sha256=_file_sha(path),uint8_sha256=_hash(arr),native_keys_sha256=key_hash,
                           train_roster_sha256=source_sha,zero=int(h[0]),at_cap=int(h[-1]),day0_rows=zeros_first))
    np.testing.assert_array_equal(arr,read(split,part))
    return h,zeros_first


def build():
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/"export.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        start=time.monotonic()
        days=_calendar()
        daily,hashes=_histogram(days)
        source_sha=hashlib.sha256("".join(hashes).encode()).hexdigest()
        priority=[("train",264),("train",335),("val",0),("val",1),("test",0),("test",1)]
        order=priority+[(s,k) for s in NSHARDS for k in range(NSHARDS[s]) if (s,k) not in priority]
        totals={s:np.zeros(CAP+1,"i8") for s in NSHARDS}
        first_day=0
        for n,(s,k) in enumerate(order):
            h,z=_write(s,k,daily,days,source_sha,hashes)
            totals[s]+=h
            first_day+=z
            if n+1==len(priority):
                print("priority_ready",str(WORK),round(time.monotonic()-start,2),flush=True)
            if (n+1)%128==0:
                print("written",n+1,round(time.monotonic()-start,2),flush=True)
        stats={}
        for s,h in totals.items():
            rows=int(h.sum())
            if rows!=SIZES[s] or int(h[0])!=round(rows*AUTHOR_ZERO[s]) or int(h[50])!=round(rows*AUTHOR_CAP[s]):
                raise ValueError(f"Author's independent full-dataset zero/cap totals differ on {s}: {h[0]}, {h[50]}")
            stats[s]=dict(rows=rows,zero=int(h[0]),at_cap=int(h[50]),zero_fraction=float(h[0]/rows),
                          cap_fraction=float(h[-1]/rows),mean_capped=float(h@np.arange(51)/rows),
                          pooled_log1p_mean_float64=float(h@np.log1p(np.arange(51,dtype="f4")).astype("f8")/rows),
                          histogram=h.tolist(),combined_count_sha256=hashlib.sha256("".join(sha(s,i) for i in range(NSHARDS[s])).encode()).hexdigest())
        if first_day!=23755568:
            raise ValueError("Different Moscow first-day count")
        bytes_used=sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
        if bytes_used>450_000_000:
            raise ValueError("Exposure archive exceeded disk budget")
        _commit_json(HERE/"exposure-full.json",dict(algorithm=ALGORITHM,source_shards=512,train_roster_sha256=source_sha,
                      moscow_train_days=days.tolist(),cap=CAP,first_day_rows_all_zero=first_day,stats=stats,
                      every_shard_roundtrip_verified=True,bytes_including_per_part_receipts=bytes_used))
        print("complete",stats["train"]["rows"],bytes_used,"RSS_MiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
              "seconds",round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    build()
