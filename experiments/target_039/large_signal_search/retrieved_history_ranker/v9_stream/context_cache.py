"""Store the exact 20 native float16 v9 feed-context columns and their input receipt."""
import argparse
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl

from ..performance_audit.v9_cpu import SHA


def path(root, split, part):
    return Path(root) / split / f"{int(part):03d}.v9ctx"


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view("u1")).hexdigest()


def inputs(split, part, loc, table, counts, hcounts, arrays, names):
    keys = np.column_stack((np.repeat(loc.feed, counts), loc.iid)).astype("<i4")
    hh = hashlib.sha256()
    for arr in (counts, hcounts, arrays["cand_emb_idx"], arrays["hist_emb_idx"], arrays["user_emb"],
                arrays["hist_event_type"], arrays["cand_f1"], table):
        v = np.ascontiguousarray(arr)
        hh.update(repr((v.dtype.str, v.shape)).encode("ascii"))
        hh.update(v.view("u1"))
    return dict(version=1,split=split,part=int(part),rows=len(keys),names=list(names),
                author_context=SHA["context"][1],author_names=SHA["names"][1],
                transform="numpy.nan_to_num(nan=0), clip[-10,10], little-endian IEEE binary16",
                key_sha=digest(keys),source_sha=hh.hexdigest())


def encode(values):
    """Split float16 bytes by column/significance before lossless Zstandard compression."""
    word = np.ascontiguousarray(values, dtype="<f2")
    planes = np.ascontiguousarray(word.view("u1").reshape(len(word), 20, 2).transpose(1,2,0))
    sink = io.BytesIO()
    pl.DataFrame({"planes":planes.ravel()}).write_ipc(sink, compression="zstd")
    return sink.getvalue()


def decode(payload, rows):
    frame = pl.read_ipc(io.BytesIO(payload))
    if frame.schema != {"planes":pl.UInt8} or len(frame) != rows * 40:
        raise ValueError("Unexpected compressed v9 context layout")
    planes = frame["planes"].to_numpy().reshape(20,2,rows)
    return np.ascontiguousarray(planes.transpose(2,0,1)).view("<f2").reshape(rows,20)


def read(src, expected):
    with ZipFile(src) as archive:
        proof = json.loads(archive.read("proof.json"))
        if proof["input"] != expected:
            raise ValueError(f"v9 context for {src} differs in native keys or source features")
        values = decode(archive.read("planes.arrow"), expected["rows"])
    if digest(values) != proof["feature_sha"]:
        raise ValueError(f"Decoded v9 context SHA mismatch for {src}")
    return values


def write(dst, values, expected):
    if values.dtype != np.dtype("<f2") or values.shape != (expected["rows"],20):
        raise ValueError("Only cast model inputs can be cached")
    dst.parent.mkdir(parents=True, exist_ok=True)
    proof = dict(input=expected,feature_sha=digest(values))
    with tempfile.NamedTemporaryFile(dir=dst.parent, prefix=dst.name+".",suffix=".staging") as tmp:
        with ZipFile(tmp,"w") as archive:
            archive.writestr("proof.json",json.dumps(proof,sort_keys=True))
            archive.writestr("planes.arrow",encode(values))
        tmp.flush()
        restored = read(tmp.name, expected)
        if not np.array_equal(restored.view("u2"),values.view("u2")):
            raise ValueError("v9 context failed exact round trip")
        try:
            os.link(tmp.name, dst)
        except FileExistsError:
            if digest(read(dst, expected)) != proof["feature_sha"]:
                raise ValueError(f"Different cache already exists at {dst}")


def main():
    import torch
    from . import data
    from .. import train
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--split",choices=("train","val","test"),default="train")
    cli.add_argument("--parts",nargs="+",type=int,required=True)
    args = cli.parse_args()
    if len(set(args.parts)) != len(args.parts) or not set(args.parts).issubset(set(train.parts(args.split))):
        raise ValueError("Select distinct complete native shards of the chosen split")
    torch.set_num_threads(2)
    bank = train.vectors(args.split)
    for part in args.parts:
        dst = data.stage_context(args.split,part,bank,args.root)
        print(str(dst),dst.stat().st_size,flush=True)


if __name__ == "__main__":
    main()
