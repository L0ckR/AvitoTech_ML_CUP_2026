"""Check Kaggle's scaled matrix against the published PyTorch input loader on official rows."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data import loader
from avito_ranker.features.names import ENCODER_INPUTS
from avito_ranker.features.store import load_input
from avito_ranker.model.inputs import InputView

from .kaggle_inputs import write_json
from .kaggle_package import WORK
from .kaggle_ranker_static import probe_indices
from .ranker_pack import columns, key, rounding_entries
from .storage import digest


def local(target):
    torch.set_num_threads(4)
    cols=[c for c in columns() if c.file not in ENCODER_INPUTS]
    view=InputView(tuple(cols))
    record=dict(columns=[list(key(c)) for c in cols],splits={})
    for split in ("val","test","train"):
        arrays={c.file:load_input(split,c.file) for c in cols}
        n=len(next(iter(arrays.values())))
        def native(indices):
            with patch.object(loader,"load_input",lambda s,k,**kw:arrays[k][indices]):
                return loader._inputs_on_device(split,view,torch.device("cpu")).numpy()
        probe=probe_indices(n)
        summary=dict(rows=n,probe_rows=len(probe),probe_sha256=hashlib.sha256(native(probe).tobytes()).hexdigest())
        header=io.BytesIO()
        np.lib.format.write_array_header_1_0(header,dict(descr="<f2",fortran_order=False,shape=(n,len(cols))))
        sha=hashlib.sha256()
        file_sha=hashlib.sha256(header.getvalue())
        for start in range(0,n,262144):
            block=memoryview(native(slice(start,start+262144))).cast("B")
            sha.update(block)
            file_sha.update(block)
            if split=="train" and start and start%(262144*128)==0:
                print(f"Compared local training loader through row {start:,}",flush=True)
        summary.update(payload_sha256=sha.hexdigest(),sha256=file_sha.hexdigest())
        record["splits"][split]=summary
        print(split,summary,flush=True)
    target.parent.mkdir(parents=True,exist_ok=True)
    write_json(target,record)


def rounding_candidates(expected,dest):
    """Record native half precision at log1p values close to an FP16 rounding boundary."""
    cols=[c for c in columns() if c.file not in ENCODER_INPUTS]
    reference=json.loads(expected.read_text())
    if reference["columns"]!=[list(key(c)) for c in cols]:
        raise ValueError("Different source columns in the native reference")
    dest.mkdir(parents=True,exist_ok=True)
    manifest=dict(reference=reference,files={})
    torch.set_num_threads(4)
    for split,spec in reference["splits"].items():
        arrays={i:load_input(split,c.file) for i,c in enumerate(cols) if c.scaling=="log_count"}
        indices,values=[],[]
        for start in range(0,spec["rows"],262144):
            pos,bits=[],[]
            for i,a in arrays.items():
                scaled=cols[i].scale(a[start:start+262144])
                u=scaled.view(np.uint32)
                # The native transforms are nonnegative. Keep a four-float32-ULP
                # neighborhood on either side; the remote full-file hash verifies coverage.
                low=(u-np.minimum(u,np.uint32(4))).view(np.float32)
                high=(u+np.uint32(4)).view(np.float32)
                rows=np.flatnonzero(low.astype(np.float16)!=high.astype(np.float16))
                pos.append((rows+start)*len(cols)+i)
                bits.append(torch.from_numpy(scaled[rows]).to(torch.float16).numpy().view(np.uint16))
            flat=np.concatenate(pos)
            order=np.argsort(flat)
            indices.append(flat[order])
            values.append(np.concatenate(bits)[order])
        file=dest/(split+"-rounding.npz")
        indices,values=np.concatenate(indices),np.concatenate(values)
        np.savez_compressed(file,index=indices,bits=values)
        manifest["files"][split]=dict(rows=spec["rows"],potential_cells=len(indices),sha256=digest(file))
        print(split,manifest["files"][split],flush=True)
    write_json(dest/"fdx-rounding-reference.json",manifest)
    write_json(dest/"dataset-metadata.json",dict(id="locker222/avito-fdx-static-rounding-20261122",
        title="Avito FDX Static Rounding 20261122",licenses=[dict(name="other")]))


def compare(expected,hosted,pinned,rounding=None):
    native=json.loads(expected.read_text())
    receipt=hosted/"fdx-static-ranker.json"
    saved=json.loads(receipt.read_text())
    if native["columns"]!=saved["columns"]:
        raise ValueError("Different static column order")
    correction=None
    if rounding is not None:
        correction=json.loads((rounding/"fdx-static-rounding.json").read_text())
    for split,fields in native["splits"].items():
        remote=saved["splits"][split]
        checks=dict(remote)
        if correction is not None:
            idx,values=rounding_entries(rounding,split,receipt,saved)
            summary=correction["splits"][split]
            checks.update(sha256=summary["canonical_sha256"],payload_sha256=summary["payload_sha256"],
                          probe_sha256=summary["probe_sha256"])
        if any(v!=checks[k] for k,v in fields.items()):
            raise ValueError(f"The native PyTorch reference and the hosted values differ on {split}")
        if split!="train":
            file=hosted/(split+".npy")
            matrix=np.load(file,mmap_mode="r")
            if (matrix.shape!=(fields["rows"],len(native["columns"])) or matrix.dtype!=np.float16 or
                    digest(file)!=remote["sha256"]):
                raise ValueError(f"Invalid downloaded {split} matrix")
            if correction is not None:
                matrix=matrix.copy()
                flat=matrix.reshape(-1)
                if (flat[idx]==values).any():
                    raise ValueError(f"Spurious rounding entries for {split}")
                flat[idx]=values
            if hashlib.sha256(memoryview(matrix).cast("B")).hexdigest()!=fields["payload_sha256"]:
                raise ValueError(f"Downloaded {split} matrix differs from the local input loader")
    report=dict(kaggle=pinned,columns=len(native["columns"]),
                receipt_sha256=digest(receipt),splits=native["splits"],
                hosted_output_bytes=sum(r["bytes"] for r in saved["splits"].values()))
    if correction is not None:
        report["rounding"]=correction
        report["rounding_receipt_sha256"]=digest(rounding/"fdx-static-rounding.json")
    write_json(Path(__file__).with_name("kaggle-static-ranker-replay.json"),report)
    print(report,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hosted",type=Path)
    parser.add_argument("--pinned",default="locker222/avito-fdx-static-ranker-inputs-20261122/1")
    parser.add_argument("--rounding-candidates",type=Path)
    parser.add_argument("--rounding",type=Path)
    args=parser.parse_args()
    expected=WORK/"verified-preparation/static_ranker/local-inputs.json"
    if args.rounding_candidates:
        rounding_candidates(expected,args.rounding_candidates)
    elif args.hosted:
        compare(expected,args.hosted,args.pinned,args.rounding)
    else:
        local(expected)
