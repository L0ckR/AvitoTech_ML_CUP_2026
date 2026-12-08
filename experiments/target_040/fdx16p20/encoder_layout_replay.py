"""Compare the private encoder roster with native local dates and the operational ranker loader."""
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from avito_ranker.data.flatten import read_feeds
from avito_ranker.features.names import ENCODER_INPUTS
from avito_ranker.features.trajectory_encoder.corpus import window_bounds
from avito_ranker.model.inputs import InputColumn

from .kaggle_package import WORK
from .ranker_pack import columns, input_blocks, key, PRESENCE
from .storage import digest


def main():
    verified = WORK/"verified-preparation"
    folder = verified/"encoder_layout/encoder-layout"
    manifest = folder/"fdx-encoder-layout.json"
    report = json.loads(manifest.read_text())
    local = json.loads((WORK/"local-encoder-layout/fdx-encoder-layout.json").read_text())
    if report["targets"] != local["targets"] or report["splits"] != local["splits"]:
        raise ValueError("Different native cloud and local scoring targets")
    for name, expected in report["files"].items():
        if digest(folder/name) != expected:
            raise ValueError(f"Different downloaded layout file {name}")
    checked = {}
    presence = InputColumn(*PRESENCE)
    cols = [c for c in columns() if c.file not in ENCODER_INPUTS or key(c)==PRESENCE]
    packed_env = dict(AVITO_RANKER_STATIC=str(verified/"static_ranker/static-ranker"),
                      AVITO_RANKER_ROUNDING=str(verified/"ranker_rounding/static-rounding"))
    with patch.dict(os.environ, {"AVITO_ENCODER_LAYOUT":str(folder)}):
        for split, spec in report["splits"].items():
            table = read_feeds(split)
            sizes = table["M"].to_numpy().astype(np.int64)
            times = table["timestamp"].to_numpy()
            selected = np.ones(len(table), dtype=bool)
            if split == "train":
                selected.fill(False)
                for i in (1,2,3):
                    start, stop = window_bounds(i)
                    selected |= (times >= start) & (times < stop)
            n, bits = input_blocks(split, [presence])
            if n != spec["rows"]:
                raise ValueError(f"Incorrect {split} ranker rows")
            hashes = hashlib.sha256()
            count = 0
            for lo in range(0, len(table), 8192):
                active = np.repeat(selected[lo:lo+8192], sizes[lo:lo+8192])
                # A finite marker tests the exact upstream definition of presence. It is never saved as a score.
                expected = presence.scale(np.where(active, np.float32(0), np.float32(np.nan))).astype(np.float16)
                received = bits(slice(count,count+len(expected)))[:,0]
                np.testing.assert_array_equal(received,expected)
                hashes.update(memoryview(received).cast("B"))
                count += len(expected)
            if count != n:
                raise ValueError(f"Missing checked rows for {split}")
            gathered = np.random.default_rng(4821).integers(n, size=8192)
            np.testing.assert_array_equal(bits(gathered)[:,0],selected[np.searchsorted(np.cumsum(sizes),gathered,side="right")])
            extra = {}
            if split in ("val","test"):
                raw_rows, raw_block = input_blocks(split,cols)
                with patch.dict(os.environ,packed_env):
                    static_rows, static_block = input_blocks(split,cols)
                if raw_rows != static_rows or n != raw_rows:
                    raise ValueError("Different rows in the two ranker input modes")
                matrix = hashlib.sha256()
                for lo in range(0,n,65536):
                    part = slice(lo,min(n,lo+65536))
                    a,b = raw_block(part),static_block(part)
                    np.testing.assert_array_equal(a.view(np.uint16),b.view(np.uint16))
                    matrix.update(memoryview(b).cast("B"))
                np.testing.assert_array_equal(raw_block(gathered),static_block(gathered))
                extra["checked_combined_columns"] = len(cols)
                extra["native_fp16_payload_sha256"] = matrix.hexdigest()
            checked[split] = {**spec, "presence_fp16_sha256":hashes.hexdigest(), **extra}
            print(split, checked[split], flush=True)
    receipt = dict(kaggle="locker222/avito-fdx-encoder-layout-20261122/1", layout_sha256=digest(manifest),
                   matching_score_targets=len(local["targets"]), splits=checked)
    Path(__file__).with_name("kaggle-encoder-layout-replay.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    main()
