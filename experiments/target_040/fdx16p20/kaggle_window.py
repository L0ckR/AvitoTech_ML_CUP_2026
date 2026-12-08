"""Produce a packed rolling-window corpus on Kaggle from the verified chronological trajectory flat."""
import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from avito_ranker.features.trajectory_encoder import corpus as native
from . import corpus_resume, encoder_memory, packed_targets
from .storage import digest


NAMES = ("seq_off","seq_split","tok_item","tok_et","tok_es","tok_cat","item_cnt","item_cnt_fe","item_cnt_new",
         "window_feeds")


def signatures(folder):
    return {name:digest((folder/(name+".npy")).resolve()) for name in NAMES}


def main():
    window = int(os.environ["FDX_WINDOW"])
    label = f"window{window}"
    source = Path(os.environ["FDX_SOURCE"])
    expected = json.loads((source/"window-signatures.json").read_text())[label]
    mounts = Path("/kaggle/input")
    def mounted(name):
        files = list(mounts.rglob(name))
        if len(files)!=1:
            raise ValueError(f"Expected one mounted {name}")
        return files[0].parent
    flat = mounted("fdx-trajectory-flat.json")
    all_corpus = mounted("fdx-corpus.json")
    temp = max((p for p in (Path("/kaggle/temp"),Path("/tmp")) if p.is_dir()),key=lambda p:shutil.disk_usage(p).free)
    dest = Path("/kaggle/working")/label
    dest.mkdir()
    with TemporaryDirectory(dir=temp) as space:
        scratch = Path(space)
        folder = scratch/label
        config = scratch/"paths.toml"
        config.write_text(f'[data]\nflat = {json.dumps(str(flat))}\n[encoder.corpus]\n{label} = "{label}"\n'
                          f'[encoder.content]\npartial = {json.dumps(str(all_corpus/"rows.npy"))}\n'
                          f'partial_mask = {json.dumps(str(all_corpus/"item_has.npy"))}\n')
        os.environ["AVITO_PATHS"] = str(config)
        with patch.object(native,"_write_sequences",corpus_resume.write_sequences):
            details = native.build_window_corpus(window)
        print("Built native " + json.dumps(details),flush=True)
        if signatures(folder)!=expected:
            raise ValueError(f"Native {label} differs from the local corpus")
        packed_targets.build(label)
        tokens = [np.load(folder/("tok_"+key+".npy"),mmap_mode="r") for key in ("item","et","es")]
        offsets = np.load(folder/"seq_off.npy",mmap_mode="r")
        first = encoder_memory.host_start_targets(folder,offsets,tokens)
        n_items = len(np.load(all_corpus/"item_has.npy",mmap_mode="r"))
        categories = encoder_memory.host_categories(folder,n_items)
        extras = {"start-targets":Path(first.filename),"category":Path(categories.filename),
                  "relative-targets":packed_targets.checked(folder)}
        files = {}
        for name,path in {**{k:folder/(k+".npy") for k in NAMES if k!="tok_cat"},**extras}.items():
            target = dest/(name+".npy")
            shutil.copyfile(path,target)
            sha = digest(target)
            if sha != (expected[name] if name in expected else digest(path)):
                raise ValueError(f"Output differs for {name}")
            files[target.name] = dict(bytes=target.stat().st_size,sha256=sha)
        record = dict(corpus=label,sequences=len(offsets)-1,events=int(offsets[-1]),files=files,
                      total_bytes=sum(f["bytes"] for f in files.values()))
        (dest/f"fdx-{label}.json").write_text(json.dumps(record,indent=2)+"\n")
        print(f"Verified {label} over {record['sequences']:,} sequences and {record['events']:,} events",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    if args.reference:
        if not args.output:
            parser.error("--reference requires --output")
        result = {}
        for i in (1,2,3):
            result[f"window{i}"] = signatures(args.reference/f"win{i}")
            print(f"Hashed window {i}",flush=True)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
    else:
        main()
