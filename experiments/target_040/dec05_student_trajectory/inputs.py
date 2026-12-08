"""Attach the checked SASRec export after the student's 28 bounded native inputs."""
import json

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.model.inputs import InputView

from ..dec04_bounded_features.native import JoinedInputs
from ..dec05_native_trajectory.inputs import ENCODER, array_sha, encoder_cols, sha
from ..fdx16p20.encoder_memory import HostArray
from .cache import OUT, SOURCE


def attach_cached(split, data):
    p = OUT/f"{split}.npy"
    record = json.loads((OUT/f"{split}.json").read_text())
    protocol = record["protocol"]
    table = read_feeds(split)
    if split=="train":
        table = table[np.load(SOURCE/"source-fidx.npy")]
    cols = encoder_cols()
    if (record.get("sha256")!=sha(p) or protocol["encoder_sha256"]!=sha(ENCODER)
            or record["complete_feeds"]!=data.n_feeds or protocol["rows"]!=data.n_candidates
            or protocol["input_feed_ids_sha256"]!=array_sha(table["feed_id"].to_numpy())
            or protocol["input_order"]!=[c.file for c in cols] or len(data.view.columns)!=28):
        raise ValueError(f"{split} sequence export or bounded native feature roster differs")
    np.testing.assert_array_equal(table["M"].to_numpy(),data.feed_sizes)
    values = np.load(p,mmap_mode="c")
    if values.shape!=(data.n_candidates,len(cols)) or values.dtype!=np.float16:
        raise ValueError("Invalid six-column export")
    if data.device.type=="cuda" and torch.cuda.mem_get_info(data.device)[0]<values.nbytes+4*(1<<30):
        extra = HostArray(values,data.device)
    else:
        extra = torch.from_numpy(values).to(data.device)
    data.inputs = JoinedInputs(data.inputs,extra)
    data.view = InputView(data.view.columns + cols)
