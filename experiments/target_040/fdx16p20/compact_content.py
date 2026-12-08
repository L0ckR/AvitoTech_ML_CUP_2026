"""Keep one copy of the all-zero content vector and verify every original item row."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from avito_ranker.features.trajectory_encoder.files import content_files
from avito_ranker.paths import root
from .hot_arrays import active_file, stamp
from .storage import digest, read_payload


class IndexedContent:
    def __init__(self,rows,index):
        self.rows,self.index = rows,index
        self.shape = (len(index),rows.shape[1])

    def __getitem__(self,items):
        return self.rows[self.index[items]]

    def __len__(self):
        return len(self.index)


def locations(content,base):
    key=hashlib.sha256(str(content.resolve()).encode()).hexdigest()[:12]
    return base/"compact-content"/key


def ready(content,mask,base):
    folder=locations(content,base)
    proof=folder/"verified.json"
    if not proof.exists():
        return None
    stored=json.loads(proof.read_text())
    paths=[folder/"rows.npy",folder/"index.npy"]
    if stored["source"]!=[stamp(content),stamp(mask)] or stored["targets"]!=[stamp(p) for p in paths]:
        raise ValueError("The compact content lookup changed after verification")
    return paths


def blocks(file,source,chunk):
    buf=np.empty((chunk,source.shape[1]),np.int8)
    with read_payload(file,source.offset) as (stream,regular):
        for lo in range(0,len(source),chunk):
            block=buf[:min(chunk,len(source)-lo)]
            dest=memoryview(block).cast("B")
            pos=0
            while pos<len(dest):
                n=stream.readinto(dest[pos:pos+(1<<20)])
                if not n:
                    raise EOFError(file)
                pos+=n
            yield lo,block
            if regular:
                os.posix_fadvise(stream.fileno(),source.offset+lo*source.shape[1],len(dest),os.POSIX_FADV_DONTNEED)


def start_array(stream,shape,dtype):
    np.lib.format.write_array_header_1_0(stream,dict(descr=np.dtype(dtype).str,fortran_order=False,shape=shape))


def pack(content,mask_file,base,chunk=131072):
    folder=locations(content,base)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if ready(content,mask_file,base):
            return json.loads((folder/"verified.json").read_text())
        initial=[stamp(content),stamp(mask_file)]
        file=active_file(content)
        source=np.load(file,mmap_mode="r")
        mask=np.load(mask_file,mmap_mode="r")
        if source.ndim!=2 or source.dtype!=np.int8 or mask.shape!=(len(source),) or mask.dtype!=np.bool_:
            raise ValueError("Unexpected content table")
        count=int(mask.sum(dtype=np.int64))
        width=source.shape[1]
        rows_file,index_file=folder/"rows.pending",folder/"index.pending"
        with rows_file.open("wb") as output, index_file.open("wb") as lookup:
            start_array(output,(count+1,width),np.int8)
            start_array(lookup,(len(source),),np.int32)
            output.write(bytes(width))
            next_row=1
            for lo,block in blocks(file,source,chunk):
                has=mask[lo:lo+len(block)]
                ids=has.cumsum(dtype=np.int32)
                selected=np.ascontiguousarray(block[has])
                lookup.write(np.where(has,ids+(next_row-1),0).astype(np.int32,copy=False))
                output.write(selected)
                next_row+=len(selected)
                if lo%(16*chunk)==0:
                    for stream in (output,lookup):
                        stream.flush()
                        os.fdatasync(stream.fileno())
                        os.posix_fadvise(stream.fileno(),0,stream.tell(),os.POSIX_FADV_DONTNEED)
        if next_row!=count+1:
            raise ValueError("Content row count changed")
        dense=np.load(rows_file,mmap_mode="r")
        index=np.load(index_file,mmap_mode="r")
        compact=IndexedContent(dense,index)
        for lo,block in blocks(file,source,chunk):
            span=slice(lo,lo+len(block))
            if not np.array_equal(index[span]>0,mask[span]) or not np.array_equal(compact[span],block):
                raise ValueError(f"Content reconstruction differs at or after item {lo}")
        if [stamp(content),stamp(mask_file)]!=initial:
            raise ValueError("Content sources changed during packing")
        paths=[folder/"rows.npy",folder/"index.npy"]
        for src,dst in zip((rows_file,index_file),paths,strict=True):
            src.replace(dst)
        record=dict(source=initial,targets=[stamp(p) for p in paths],sha256=[digest(p) for p in paths],
                    items=len(source),present=count,original_bytes=source.nbytes,
                    packed_bytes=dense.nbytes+index.nbytes,all_rows_equal=True)
        temp=folder/"verified.pending"
        temp.write_text(json.dumps(record,indent=2)+"\n")
        temp.replace(folder/"verified.json")
        return record


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table",choices=("partial","full"))
    name=parser.parse_args().table
    result=pack(*content_files(name),root())
    summary={k:v for k,v in result.items() if k not in ("source","targets")}
    Path(__file__).with_name("compact-content-"+name+"-check.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(name,summary,flush=True)
