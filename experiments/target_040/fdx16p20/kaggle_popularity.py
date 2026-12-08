"""Rebuild the nine popularity inputs used by both FDX ranker views on Kaggle CPU."""
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from avito_ranker.data.flatten import SPLITS
from avito_ranker.features import exposure
from avito_ranker.features.names import EXPOSURE_INPUT
from avito_ranker.features.store import save_input
from . import counts, covis
from .storage import digest


def restore_positions(split_flat, output):
    feeds = pl.read_parquet(split_flat/"feeds.parquet")
    for file, size, offset, dtype in (("cand_fidx","M","cand_off",np.int32),
                                      ("hist_hpos","H","hist_off",np.int16)):
        lengths = feeds[size].to_numpy().astype(np.int64)
        offsets = feeds[offset].to_numpy().astype(np.int64)
        if not np.array_equal(np.cumsum(lengths)-lengths,offsets):
            raise ValueError(f"Noncontiguous {size} offsets in {split_flat}")
        column = np.lib.format.open_memmap(output/(file+".npy"),"w+",dtype=dtype,shape=(int(lengths.sum()),))
        for start in range(0,len(lengths),8192):
            stop = min(start+8192,len(lengths))
            lo,hi = int(offsets[start]),int(offsets[stop-1]+lengths[stop-1])
            if file == "cand_fidx":
                values = np.repeat(np.arange(start,stop,dtype=np.int32),lengths[start:stop])
            else:
                values = np.arange(lo,hi)-np.repeat(offsets[start:stop],lengths[start:stop])
            column[lo:hi] = values
        column.flush()


def main():
    source = Path(os.environ["FDX_SOURCE"])
    markers = list(Path("/kaggle/input").rglob("fdx-trajectory-flat.json"))
    if len(markers) != 1 or json.loads(markers[0].read_text()) != json.loads((source/"trajectory-flat-signatures.json").read_text()):
        raise ValueError("Missing or changed chronological trajectory inputs")
    expected = json.loads((source/"popularity-signatures.json").read_text())
    output = Path("/kaggle/working/popularity")
    output.mkdir()
    temp = max((p for p in (Path("/kaggle/temp"),Path("/tmp")) if p.is_dir()),key=lambda p:shutil.disk_usage(p).free)
    with TemporaryDirectory(dir=temp) as work:
        scratch = Path(work)
        for split in SPLITS:
            src = markers[0].parent/split
            dest = scratch/"flat"/split
            dest.mkdir(parents=True)
            (output/split).mkdir()
            for file in src.iterdir():
                (dest/file.name).symlink_to(file)
            restore_positions(src,dest)
        config = scratch/"paths.toml"
        config.write_text(f'[data]\nflat = "flat"\nfeature_cache = {json.dumps(str(output))}\n')
        os.environ["AVITO_PATHS"] = str(config)
        for split,values in exposure.build_exposure().items():
            save_input(output,split,EXPOSURE_INPUT,values,False)
        del values
        print("Built chronological candidate exposure",flush=True)
        counts.build()
        covis.build()
        for family,splits in expected.items():
            for split,record in splits.items():
                for name,sha in record["sha256"].items():
                    file = output/split/(name+".npy")
                    values = np.load(file,mmap_mode="r")
                    if values.shape != (record["candidates"],) or values.dtype != np.float32 or digest(file) != sha:
                        raise ValueError(f"Different {family} ranking input {split}/{name}")
            print(f"Verified {family} on train, val and test",flush=True)
    (output/"fdx-popularity.json").write_text(json.dumps(expected,indent=2)+"\n")


if __name__ == "__main__":
    main()
