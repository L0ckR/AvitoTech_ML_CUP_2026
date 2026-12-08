"""Pack the 29 encoder-independent inputs shared by the two released ranker recipes."""
import hashlib
import inspect
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from avito_ranker.features.names import ENCODER_INPUTS
from avito_ranker.model.inputs import InputColumn
from avito_ranker.paths import _table

from .ranker_pack import columns, key, transform
from .storage import digest


def marker(mounts,name,sha):
    files=list(mounts.rglob(name))
    if len(files)!=1 or digest(files[0])!=sha:
        raise ValueError(f"Missing or changed {name}")
    return files[0]


def probe_indices(n):
    return np.unique(np.r_[0,n-1,np.random.default_rng(20261122).integers(n,size=4096)]).astype("<i8")


def source_arrays(split,context,popularity):
    c=json.loads(context.read_text())
    p=json.loads(popularity.read_text())
    n=c["candidates"][split]
    sources={v["feature"]:(context.parent/f,v["sha256"]) for f,v in c["files"].items() if v["split"]==split}
    for family in p.values():
        if family[split]["candidates"]!=n:
            raise ValueError(f"Different source roster for {split}")
        for name,sha in family[split]["sha256"].items():
            if name in sources:
                raise ValueError(f"Duplicate static input {name}")
            sources[name]=(popularity.parent/split/(name+".npy"),sha)
    return n,sources


def build(context,popularity,dest):
    cols=[c for c in columns() if c.file not in ENCODER_INPUTS]
    dest.mkdir(parents=True,exist_ok=True)
    record=dict(columns=[list(key(c)) for c in cols],transform=inspect.getsource(InputColumn.scale),
                context_sha256=digest(context),popularity_sha256=digest(popularity),splits={})
    for split in ("val","test","train"):
        n,sources=source_arrays(split,context,popularity)
        if set(sources)!={c.file for c in cols}:
            raise ValueError(f"Unexpected static ranker columns in {split}")
        arrays=[]
        for c in cols:
            file,sha=sources[c.file]
            arr=np.load(file,mmap_mode="r",allow_pickle=False)
            if arr.shape!=(n,) or arr.dtype!=np.float32 or digest(file)!=sha:
                raise ValueError(f"Wrong underlying float32 feature {split}/{c.file}")
            arrays.append(arr)
        print(f"Verified all {len(cols)} raw inputs for {split} ({n:,} rows)",flush=True)
        target=dest/(split+".npy")
        values=np.lib.format.open_memmap(target,mode="w+",dtype=np.float16,shape=(n,len(cols)))
        payload=hashlib.sha256()
        for pos in range(0,n,262144):
            span=slice(pos,pos+262144)
            block=transform(arrays,cols,span)
            if not np.isfinite(block).all():
                raise ValueError(f"Nonfinite transformed input at {split} row {pos}")
            values[span]=block
            payload.update(memoryview(block).cast("B"))
        values.flush()
        probe=probe_indices(n)
        probe_sha=hashlib.sha256(values[probe].tobytes()).hexdigest()
        del values,arrays,arr
        record["splits"][split]=dict(rows=n,bytes=target.stat().st_size,sha256=digest(target),
            payload_sha256=payload.hexdigest(),probe_rows=len(probe),probe_sha256=probe_sha)
        print(f"Packed {split} {target.stat().st_size:,} bytes",flush=True)
    (dest/"fdx-static-ranker.json").write_text(json.dumps(record,indent=2)+"\n")


def main():
    mounts=Path("/kaggle/input")
    context=marker(mounts,"fdx-context.json",os.environ["FDX_CONTEXT_SHA"])
    popularity=marker(mounts,"fdx-popularity.json",os.environ["FDX_POPULARITY_SHA"])
    with TemporaryDirectory() as tmp:
        config=Path(tmp)/"paths.toml"
        config.write_text("[configs]\nrecipes = "+json.dumps(str(Path(os.environ["FDX_SOURCE"])/"configs/recipes"))+"\n")
        os.environ["AVITO_PATHS"]=str(config)
        _table.cache_clear()
        build(context,popularity,Path("/kaggle/working/static-ranker"))


if __name__=="__main__":
    main()
