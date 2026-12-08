"""Gather full or popularity-light ranker inputs from immutable chronological matrices."""
from functools import lru_cache
import json
import os
from pathlib import Path

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds

from .ranker_pack import columns, key
from .storage import digest


class BlockView:
    def __init__(self,blocks,positions,device):
        self.blocks=blocks
        self.positions=np.asarray(positions,dtype=np.intp)
        self.device=torch.device(device)
        self.shape=(blocks[-1][1],len(positions))
        self.direct=np.array_equal(self.positions,np.arange(len(positions)))

    def __getitem__(self,index):
        rows=index.detach().cpu().numpy()
        if rows.dtype.kind not in "iu":
            raise IndexError("Ranker inputs need integer candidate rows")
        flat=rows.ravel()
        if flat.size and (flat.min()<0 or flat.max()>=self.shape[0]):
            raise IndexError("Candidate outside the supplied chronological ranker blocks")
        out=np.empty((len(flat),len(self.positions)),dtype=np.float16)
        for start,end,matrix in self.blocks:
            mask=(flat>=start)&(flat<end)
            if mask.any():
                selected=matrix[flat[mask]-start]
                out[mask]=selected[:,:len(self.positions)] if self.direct else selected[:,self.positions]
        return torch.from_numpy(out.reshape((*rows.shape,len(self.positions)))).to(self.device)


@lru_cache(maxsize=6)
def open_blocks(split,specs,complete):
    expected=[list(key(c)) for c in columns()]
    parts=("early","window1","window2","window3") if split=="train" else (split,)
    if (complete and len(specs)!=len(parts)) or not 0<len(specs)<=len(parts):
        raise ValueError(f"Incomplete or excessive ranker blocks for {split}")
    table=read_feeds(split)
    offsets=np.r_[table["cand_off"].to_numpy(),table["M"].to_numpy().sum(dtype=np.int64)]
    result=[]
    end_feed=0
    for part,(marker,sha,matrix_file) in zip(parts,specs):
        file=Path(marker)
        record=json.loads(file.read_text())
        if (digest(file)!=sha or record["split"]!=split or record["part"]!=part or record["columns"]!=expected
                or record["first_feed"]!=end_feed or not end_feed<record["end_feed"]<=len(table)):
            raise ValueError(f"Different candidate range, order or lineage in {split}/{part}")
        end_feed=record["end_feed"]
        lo,hi=record["first_row"],record["end_row"]
        if lo!=offsets[record["first_feed"]] or hi!=offsets[end_feed]:
            raise ValueError(f"Candidate offsets differ for {part}")
        source=Path(matrix_file)
        matrix=np.load(source,mmap_mode="r",allow_pickle=False)
        if (matrix.shape!=(hi-lo,len(expected)) or matrix.dtype!=np.float16 or
                source.stat().st_size!=record["bytes"] or digest(source)!=record["sha256"]):
            raise ValueError(f"Different packed matrix for {part}")
        result.append((lo,hi,matrix))
    if complete and end_feed!=len(table):
        raise ValueError(f"Missing terminal ranker rows for {split}")
    return tuple(result)


def make_view(split,entries,requested,device,*,complete=True):
    specs=tuple((entry["manifest"],entry["sha256"],entry["matrix"]) for entry in entries)
    blocks=open_blocks(split,specs,complete)
    positions={key(c):i for i,c in enumerate(columns())}
    return BlockView(blocks,[positions[key(c)] for c in requested],device)


def hosted_view(split,requested,device):
    config=json.loads(Path(os.environ["AVITO_RANKER_BLOCKS"]).read_text())
    return make_view(split,config[split],requested,device)
