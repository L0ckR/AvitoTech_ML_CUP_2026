"""Pack the union of both native ranker input views once, with the original fp16 casts."""
import argparse
import fcntl
from functools import lru_cache
import inspect
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data import loader
from avito_ranker.features.store import load_input
from avito_ranker.features.names import ENCODER_INPUTS
from avito_ranker.model.config import load_recipe
from avito_ranker.model.inputs import InputColumn, InputView
from avito_ranker.paths import path, root
from .encoder_memory import resident_array
from .hot_arrays import stamp
from .storage import digest


def key(column):
    return (column.file,getattr(column,"scaling","raw"))


PRESENCE = ("pre2_fe","presence")


def presence_layout(split,cols):
    folder=os.environ.get("AVITO_ENCODER_LAYOUT")
    if folder and any(key(c)==PRESENCE for c in cols):
        root=Path(folder)
        return root/"fdx-encoder-layout.json", root/(split+"-presence.npy")
    return None


def read_presence(split,files):
    manifest,file=files
    record=json.loads(manifest.read_text())
    spec=record["splits"][split]
    rows=spec["rows"]
    packed=np.load(file,mmap_mode="r",allow_pickle=False)
    if (record["column"]!=list(PRESENCE) or record["bitorder"]!="little" or packed.dtype!=np.uint8
            or packed.shape!=((rows+7)//8,) or digest(file)!=spec["presence_sha256"]
            or (rows%8 and int(packed[-1])>>(rows%8))):
        raise ValueError(f"Different encoder coverage for {split}")

    def read(span):
        if isinstance(span,slice):
            start,stop,step=span.indices(rows)
            if step==1:
                if stop<=start:
                    return np.empty(0,np.uint8)
                values=np.unpackbits(packed[start//8:(stop+7)//8],bitorder="little")
                return values[start%8:start%8+stop-start]
            span=np.arange(start,stop,step,dtype=np.int64)
        idx=np.asarray(span)
        if idx.dtype==bool:
            if idx.shape!=(rows,):
                raise IndexError("Wrong candidate mask length")
            idx=np.flatnonzero(idx)
        if idx.dtype.kind not in "iu" or np.any(idx>=rows) or np.any(idx < -rows):
            raise IndexError("Invalid candidate row in presence input")
        idx=np.where(idx<0,idx+rows,idx)
        return (packed[idx//8]>>(idx%8)) & 1
    return rows,read


def columns():
    unique={}
    for name in ("full","popularity_light"):
        for column in load_recipe(name).view.columns:
            unique.setdefault(key(column),column)
    return list(unique.values())


def signature(split,cols):
    cache=path("data.feature_cache")/split
    source=dict(columns=[list(key(c)) for c in cols],transform=inspect.getsource(InputColumn.scale))
    layout=presence_layout(split,cols)
    if layout:
        source["encoder_layout"]=[stamp(file) for file in layout]
        cols=[c for c in cols if key(c)!=PRESENCE]
    if "AVITO_RANKER_STATIC" in os.environ:
        folder=Path(os.environ["AVITO_RANKER_STATIC"])
        source["static"]=[stamp(folder/n) for n in ("fdx-static-ranker.json",split+".npy")]
        cols=[c for c in cols if c.file in ENCODER_INPUTS]
        if "AVITO_RANKER_ROUNDING" in os.environ:
            correction=Path(os.environ["AVITO_RANKER_ROUNDING"])
            source["rounding"]=[stamp(correction/n) for n in ("fdx-static-rounding.json",split+"-patch.npz")]
    source["sources"]=[stamp(cache/(c.file+".npy")) for c in cols]
    return source


def transform(arrays,cols,span):
    block=np.empty((len(arrays[0][span]),len(cols)),dtype=np.float16)
    for k,(a,c) in enumerate(zip(arrays,cols,strict=True)):
        block[:,k]=c.scale(a[span])
    return block


def rounding_entries(folder,split,source_file,source):
    record=json.loads((folder/"fdx-static-rounding.json").read_text())
    entry=record["splits"][split]
    file=folder/(split+"-patch.npz")
    if (record["source_sha256"]!=digest(source_file) or record["columns"]!=source["columns"] or
            entry["base_sha256"]!=source["splits"][split]["sha256"] or digest(file)!=entry["patch_sha256"]):
        raise ValueError(f"Wrong native rounding correction for {split}")
    with np.load(file,allow_pickle=False) as data:
        idx,bits=data["index"],data["bits"]
    if (idx.dtype!=np.int64 or idx.shape!=(entry["changed_cells"],) or bits.dtype!=np.uint16 or
            bits.shape!=idx.shape or np.any(np.diff(idx)<=0) or
            (len(idx) and (idx[0]<0 or idx[-1]>=entry["rows"]*len(source["columns"])))):
        raise ValueError(f"Invalid native rounding entries for {split}")
    return idx,bits.view(np.float16)


def apply_rounding(block,span,n_rows,static_positions,entries):
    idx,values=entries
    width=len(static_positions)
    if isinstance(span,slice) and span.step in (None,1):
        start,stop,_=span.indices(n_rows)
        lo,hi=np.searchsorted(idx,[start*width,stop*width])
        chosen=idx[lo:hi]
        block[chosen//width-start,static_positions[chosen%width]]=values[lo:hi]
    else:
        rows=np.arange(*span.indices(n_rows)) if isinstance(span,slice) else np.asarray(span)
        for pos,value in zip(idx,values,strict=True):
            block[rows==pos//width,static_positions[pos%width]]=value


def input_blocks(split,cols):
    layout=presence_layout(split,cols)
    coverage_rows,presence=read_presence(split,layout) if layout else (None,None)
    if "AVITO_RANKER_STATIC" in os.environ:
        folder=Path(os.environ["AVITO_RANKER_STATIC"])
        source_file=folder/"fdx-static-ranker.json"
        record=json.loads(source_file.read_text())
        static_cols=[c for c in cols if c.file not in ENCODER_INPUTS]
        if record["columns"]!=[list(key(c)) for c in static_cols] or record["transform"]!=inspect.getsource(InputColumn.scale):
            raise ValueError("Different column order or scaling in the static ranker inputs")
        file=folder/(split+".npy")
        base=np.load(file,mmap_mode="r")
        rows=record["splits"][split]["rows"]
        if (base.shape!=(rows,len(static_cols)) or base.dtype!=np.float16 or
                digest(file)!=record["splits"][split]["sha256"]):
            raise ValueError(f"Different packed static ranker data for {split}")
        slots={key(c):i for i,c in enumerate(static_cols)}
        static_positions=np.array([cols.index(c) for c in static_cols])
        correction=os.environ.get("AVITO_RANKER_ROUNDING")
        entries=rounding_entries(Path(correction),split,source_file,record) if correction else None
        dynamic={key(c):load_input(split,c.file) for c in cols
                 if c.file in ENCODER_INPUTS and not (presence and key(c)==PRESENCE)}
        if (presence and coverage_rows!=rows) or any(a.shape!=(rows,) for a in dynamic.values()):
            raise ValueError(f"Misaligned encoder inputs for {split}")
        def block(span):
            result=np.empty((len(base[span]),len(cols)),dtype=np.float16)
            for i,c in enumerate(cols):
                k=key(c)
                if presence and k==PRESENCE:
                    result[:,i]=presence(span)
                else:
                    result[:,i]=base[span,slots[k]] if k in slots else c.scale(dynamic[k][span])
            if entries is not None:
                apply_rounding(result,span,rows,static_positions,entries)
            return result
        return rows,block
    if presence:
        raw={key(c):load_input(split,c.file) for c in cols if key(c)!=PRESENCE}
        if any(a.shape!=(coverage_rows,) for a in raw.values()):
            raise ValueError(f"Misaligned encoder coverage for {split}")
        def block(span):
            return np.column_stack([presence(span) if key(c)==PRESENCE else c.scale(raw[key(c)][span])
                                    for c in cols]).astype(np.float16)
        return coverage_rows,block
    arrays=[load_input(split,c.file) for c in cols]
    rows=len(arrays[0])
    if any(a.shape!=(rows,) for a in arrays):
        raise ValueError(f"Misaligned candidate inputs for {split}")
    return rows,lambda span:transform(arrays,cols,span)


def locations(split):
    folder=root()/"packed-ranker"
    return folder/(split+".npy"),folder/(split+".json")


def build(split):
    target,proof=locations(split)
    target.parent.mkdir(parents=True,exist_ok=True)
    cols=columns()
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        source=signature(split,cols)
        if proof.exists():
            prior=json.loads(proof.read_text())
            if target.is_file() and prior["source"]==source and prior["target"]==stamp(target):
                return
        n,read_block=input_blocks(split,cols)
        pending=target.with_suffix(".partial")
        matrix=np.lib.format.open_memmap(pending,mode="w+",shape=(n,len(cols)),dtype=np.float16)
        for lo in range(0,n,262144):
            sl=slice(lo,lo+262144)
            matrix[sl]=read_block(sl)
        matrix.flush()
        del matrix
        sha=digest(pending)
        if signature(split,cols)!=source:
            raise ValueError("Ranker inputs changed during packing")
        pending.replace(target)
        record=dict(source=source,target=stamp(target),rows=n,columns=len(cols),sha256=sha)
        staged=proof.with_suffix(".pending")
        staged.write_text(json.dumps(record)+"\n")
        staged.replace(proof)
        print("packed ranker inputs",split,n,len(cols),flush=True)


@lru_cache(maxsize=1)
def matrix_for(split,proof_stamp):
    target,proof=locations(split)
    record=json.loads(proof.read_text())
    if record["source"]!=signature(split,columns()) or record["target"]!=stamp(target):
        raise ValueError(f"Changed packed ranker inputs for {split}")
    if "AVITO_RANKER_STATIC" in os.environ:
        matrix=np.load(target,mmap_mode="r")
    else:
        matrix=resident_array(target)
    return matrix,{tuple(k):i for i,k in enumerate(record["source"]["columns"])}


class PackedView:
    def __init__(self,matrix,positions,device):
        self.matrix,self.positions,self.device=matrix,positions,device
        self.shape=(len(matrix),len(positions))
        self.direct=positions==list(range(len(positions)))

    def __getitem__(self,index):
        selected=self.matrix[index.cpu().numpy()]
        value=selected[...,:len(self.positions)] if self.direct else selected[...,self.positions]
        return torch.from_numpy(np.ascontiguousarray(value)).to(self.device)


def view_if_ready(split,requested,device):
    if "AVITO_RANKER_BLOCKS" in os.environ:
        from .ranker_blocks import hosted_view
        return hosted_view(split,requested,device)
    _,proof=locations(split)
    if not proof.exists():
        return None
    matrix,positions=matrix_for(split,proof.stat().st_mtime_ns)
    if not all(key(c) in positions for c in requested):
        return None
    return PackedView(matrix,[positions[key(c)] for c in requested],device)


def verify():
    cache=path("data.feature_cache")/"val"
    cols=[c for c in columns() if (cache/(c.file+".npy")).is_file()]
    arrays=[load_input("val",c.file) for c in cols]
    rng=np.random.default_rng(619)
    idx=rng.integers(len(arrays[0]),size=131071)
    sample={c.file:a[idx] for c,a in zip(cols,arrays,strict=True)}
    packed=transform([sample[c.file] for c in cols],cols,slice(None))
    with patch.object(loader,"load_input",lambda _s,k,**_kw:sample[k]):
        for requested in (cols,cols[3::2],cols[::-1]):
            baseline=loader._inputs_on_device("val",InputView(tuple(requested)),torch.device("cpu"))
            positions=[cols.index(c) for c in requested]
            view=PackedView(packed,positions,torch.device("cpu"))
            torch.testing.assert_close(view[torch.arange(len(idx))],baseline,rtol=0,atol=0)
            chosen=torch.arange(34*97).view(34,97)
            torch.testing.assert_close(view[chosen],baseline[chosen],rtol=0,atol=0)
    record=dict(source="val",rows=len(idx),tested_columns=len(cols),views=3,bit_equal=True)
    Path(__file__).with_name("packed-ranker-check.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("verify","train"))
    action=p.parse_args().action
    verify() if action=="verify" else build(action)
