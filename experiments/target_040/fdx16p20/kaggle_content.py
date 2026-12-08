"""Complete the full item content used by the six window encoders and by scoring on Kaggle CPU."""
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from avito_ranker.features.trajectory_encoder.corpus import _first_embedding_row
from .storage import digest


def complete(partial_rows, partial_index, ids, embedding_indices, embeddings, dest):
    seen = np.asarray(partial_index > 0)
    source = np.full(len(seen),-1,np.int64)
    _first_embedding_row(ids,embedding_indices,seen,source)
    present = int(np.count_nonzero(seen))
    rows = np.lib.format.open_memmap(dest/"rows.npy","w+",dtype=np.int8,shape=(present+1,embeddings.shape[1]))
    index = np.lib.format.open_memmap(dest/"index.npy","w+",dtype=np.int32,shape=(len(seen),))
    rows[0] = 0
    next_row = 1
    for start in range(0,len(seen),262144):
        span = slice(start,start+262144)
        mask = seen[span]
        count = int(mask.sum())
        index[span] = np.where(mask,mask.cumsum(dtype=np.int32)+next_row-1,0)
        old = partial_index[span][mask]
        existing = old > 0
        values = np.empty((count,embeddings.shape[1]),np.int8)
        values[existing] = partial_rows[old[existing]]
        values[~existing] = embeddings[source[span][mask][~existing]]
        rows[next_row:next_row+count] = values
        next_row += count
        if start%(262144*64) == 0:
            print(f"Completed full content through item {start:,}",flush=True)
    if next_row != present+1:
        raise ValueError("Full item count differs from the emitted table")
    rows.flush()
    index.flush()
    np.save(dest/"item_has.npy",seen)
    return present


def main():
    mounts = Path("/kaggle/input")
    def only(name):
        candidates = list(mounts.rglob(name))
        if len(candidates)!=1:
            raise ValueError(f"Expected one mounted {name}")
        return candidates[0]
    corpus = only("fdx-corpus.json").parent
    flat = only("fdx-trajectory-flat.json").parent/"train"
    archive_file = only("competition.zip")
    expected = json.loads((Path(os.environ["FDX_SOURCE"])/"full-content-signature.json").read_text())
    output = Path("/kaggle/working/full-content")
    output.mkdir()
    temp = max((p for p in (Path("/kaggle/temp"),Path("/tmp")) if p.is_dir()),key=lambda p:shutil.disk_usage(p).free)
    with TemporaryDirectory(dir=temp) as scratch:
        binary = Path(scratch)/"train-embeddings.bin"
        with ZipFile(archive_file) as archive:
            base = "competition/train/item_embeddings/"
            shape = json.loads(archive.read(base+"data.meta"))["shape"]
            with archive.open(base+"data.memmap") as inp, binary.open("xb") as out:
                shutil.copyfileobj(inp,out,length=8<<20)
        if binary.stat().st_size != int(np.prod(shape,dtype=np.int64)):
            raise ValueError("Official training embedding data is incomplete")
        def array(folder,name):
            return np.load(folder/(name+".npy"),mmap_mode="r")
        present = complete(array(corpus,"rows"),array(corpus,"index"),array(flat,"cand_item_id"),
                           array(flat,"cand_emb_idx"),np.memmap(binary,mode="r",dtype=np.int8,shape=tuple(shape)),output)
    hashes = [digest(output/name) for name in ("rows.npy","index.npy")]
    if hashes != expected["sha256"] or present != expected["present"]:
        raise ValueError("Full Kaggle content differs from the verified local reconstruction")
    record = dict(present=present,items=expected["items"],sha256=hashes,mask_sha256=digest(output/"item_has.npy"))
    (output/"fdx-full-content.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__ == "__main__":
    main()
