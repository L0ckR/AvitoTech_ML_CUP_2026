"""Derive no-test item and target counts on Kaggle for both validation-side encoders."""
import json
import os
from pathlib import Path

import numpy as np

from avito_ranker.data.flatten import SPLITS
from .storage import digest


def main():
    manifests = list(Path("/kaggle/input").rglob("fdx-corpus.json"))
    if len(manifests)!=1:
        raise ValueError("Expected the complete all-corpus input")
    src = manifests[0].parent
    corpus = json.loads(manifests[0].read_text())
    output = Path("/kaggle/working/no-test-counts")
    output.mkdir()
    expected = json.loads((Path(os.environ["FDX_SOURCE"])/"no-test-count-signatures.json").read_text())
    def array(name):
        file = src/(name+".npy")
        if digest(file)!=corpus["files"][file.name]["sha256"]:
            raise ValueError(f"Changed source {name}")
        return np.load(file,mmap_mode="r")
    codes,offsets = array("seq_split"),array("seq_off")
    items,targets = array("tok_item"),array("relative-targets")
    selected = np.flatnonzero(codes==SPLITS.index("test"))
    spans = [(int(offsets[r[0]]),int(offsets[r[-1]+1]))
             for r in np.split(selected,np.flatnonzero(np.diff(selected)!=1)+1) if len(r)]
    for name,column in (("item_cnt",None),("item_cnt_fe",1),("item_cnt_new",0)):
        count = array(name).copy()
        for a,b in spans:
            for start in range(a,b,1_000_000):
                stop = min(start+1_000_000,b)
                if column is None:
                    ids = items[start:stop]
                else:
                    delta = targets[start:stop,column]
                    valid = np.flatnonzero(delta)
                    ids = items[start + valid + delta[valid]]
                np.subtract.at(count,ids[ids>=0],1)
        file = output/(name+".npy")
        np.save(file,count)
        check = dict(sha256=digest(file),sum=int(count.sum()),items=len(count))
        if check!=expected[name] or count.min()<0:
            raise ValueError(f"Kaggle counts differ from the native no-test counts for {name}")
        print(f"Verified {name} for {len(count):,} items",flush=True)
    (output/"fdx-no-test-counts.json").write_text(json.dumps(expected,indent=2)+"\n")


if __name__=="__main__":
    main()
