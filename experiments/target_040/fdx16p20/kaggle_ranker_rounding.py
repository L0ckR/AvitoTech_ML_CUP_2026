"""Reconcile platform-dependent log1p rounding against the full native PyTorch reference."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .storage import digest


def corrected_split(split,base_folder,spec,hint_folder,hints,expected,ncol,output):
    source=base_folder/(split+".npy")
    original=np.load(source,mmap_mode="r")
    rows=expected["rows"]
    if original.shape!=(rows,ncol) or original.dtype!=np.float16:
        raise ValueError(f"Changed original static matrix for {split}")
    hint_file=hint_folder/(split+"-rounding.npz")
    if digest(hint_file)!=hints["sha256"]:
        raise ValueError(f"Incorrect reference entries for {split}")
    with np.load(hint_file,allow_pickle=False) as data:
        indices,bits=data["index"],data["bits"]
    if (indices.shape!=(hints["potential_cells"],) or indices.dtype!=np.int64 or bits.shape!=indices.shape or
            bits.dtype!=np.uint16 or np.any(np.diff(indices)<=0) or
            (len(indices) and (indices[0]<0 or indices[-1]>=rows*ncol))):
        raise ValueError("Invalid rounding reference indices")
    sha=hashlib.sha256()
    with source.open("rb") as stream:
        header=stream.read(original.offset)
    file_sha=hashlib.sha256(header)
    base_sha=hashlib.sha256(header)
    counts=np.zeros(ncol,np.int64)
    positions=[]
    correct_bits=[]
    max_abs=0.0
    for start in range(0,rows,262144):
        stop=min(start+262144,rows)
        block=np.array(original[start:stop],copy=True,order="C")
        base_sha.update(memoryview(block).cast("B"))
        left,right=np.searchsorted(indices,[start*ncol,stop*ncol])
        selected=indices[left:right]
        idx=selected-start*ncol
        half=block.view(np.uint16).reshape(-1)
        actual=half[idx]
        native=bits[left:right]
        changed=actual!=native
        if changed.any():
            if np.max(np.abs(actual[changed].astype(np.int32)-native[changed].astype(np.int32)))>1:
                raise ValueError(f"Unexpected difference larger than an FP16 ULP in {split}")
            counts+=np.bincount(selected[changed]%ncol,minlength=ncol)
            positions.append(selected[changed])
            correct_bits.append(native[changed])
            delta=native[changed].view(np.float16).astype(np.float32)-actual[changed].view(np.float16).astype(np.float32)
            max_abs=max(max_abs,float(np.abs(delta).max()))
            half[idx]=native
        buffer=memoryview(block).cast("B")
        sha.update(buffer)
        file_sha.update(buffer)
    if base_sha.hexdigest()!=spec["sha256"]:
        raise ValueError(f"Changed original static matrix for {split}")
    if sha.hexdigest()!=expected["payload_sha256"] or file_sha.hexdigest()!=expected["sha256"]:
        raise ValueError(f"The full corrected {split} matrix differs from the native input loader")
    file=output/(split+"-patch.npz")
    changed_idx=np.concatenate(positions) if positions else np.empty(0,np.int64)
    changed_bits=np.concatenate(correct_bits) if correct_bits else np.empty(0,np.uint16)
    np.savez_compressed(file,index=changed_idx,bits=changed_bits)
    probe=np.unique(np.r_[0,rows-1,np.random.default_rng(20261122).integers(rows,size=4096)])
    gathered=original[probe]
    at=np.searchsorted(probe,changed_idx//ncol)
    matched=(probe[at]==changed_idx//ncol)
    gathered.view(np.uint16)[at[matched],changed_idx[matched]%ncol]=changed_bits[matched]
    probe_sha=hashlib.sha256(gathered.tobytes()).hexdigest()
    if len(probe)!=expected["probe_rows"] or probe_sha!=expected["probe_sha256"]:
        raise ValueError(f"Incorrect sampled native rows for {split}")
    return dict(rows=rows,changed_cells=int(counts.sum()),max_abs=max_abs,by_column=counts.tolist(),
                base_sha256=spec["sha256"],canonical_sha256=file_sha.hexdigest(),payload_sha256=sha.hexdigest(),
                patch_sha256=digest(file),probe_sha256=probe_sha)


def run(base,reference,output):
    source=json.loads(base.read_text())
    hints=json.loads(reference.read_text())
    native=hints["reference"]
    if source["columns"]!=native["columns"] or set(native["splits"])!=set(source["splits"]):
        raise ValueError("Mismatched static ranker input roster")
    output.mkdir(parents=True,exist_ok=True)
    report=dict(source_sha256=digest(base),reference_sha256=digest(reference),columns=source["columns"],splits={})
    for split,spec in source["splits"].items():
        expected=native["splits"][split]
        record=corrected_split(split,base.parent,spec,reference.parent,hints["files"][split],
                               expected,len(source["columns"]),output)
        record["by_column"]={name:n for (name,_),n in zip(source["columns"],record["by_column"],strict=True) if n}
        if any(kind!="log_count" and record["by_column"].get(name) for name,kind in source["columns"]):
            raise ValueError("A feature without log1p required a rounding correction")
        report["splits"][split]=record
        print(f"Verified full native {split} file, {record['changed_cells']} half-precision values adjusted",flush=True)
    (output/"fdx-static-rounding.json").write_text(json.dumps(report,indent=2)+"\n")


def main():
    inputs=Path("/kaggle/input")
    files=[]
    for name,key in (("fdx-static-ranker.json","FDX_STATIC_SHA"),("fdx-rounding-reference.json","FDX_ROUNDING_SHA")):
        matches=list(inputs.rglob(name))
        if len(matches)!=1 or digest(matches[0])!=os.environ[key]:
            raise ValueError(f"Unexpected mounted {name}")
        files.append(matches[0])
    run(*files,Path("/kaggle/working/static-rounding"))


if __name__=="__main__":
    main()
