"""Reuse the verified evaluation counts and co-visitation columns in the native fine-tune inputs."""
import argparse
from contextlib import ExitStack
import json
from unittest.mock import patch

import numpy as np
from avito_ranker.data.flatten import read_feeds
from avito_ranker.features import covisitation, finetune_extras, item_counts
from avito_ranker.features.names import FINETUNE_EXTRAS, RANKER_INPUTS
from avito_ranker.features.store import save_inputs
from avito_ranker.paths import path
from . import counts
from .configure import RUN
from .storage import digest


def prepare_counts(cache):
    eval_splits=("val","test")
    event_types=(0,*range(5,item_counts.N_EVENT_TYPES+1))
    if any(not (cache/s/(item_counts.count_name(e)+".npy")).exists() for s in eval_splits for e in event_types):
        counts.build(event_types,evaluation_only=True)


def build(static=False):
    cache=path("data.feature_cache")
    prepare_counts(cache)
    def read(s,k):
        return np.load(cache/s/(k+".npy"),mmap_mode="r")
    def stored_counts(s,_tables,events):
        return {item_counts.count_name(e):read(s,item_counts.count_name(e)) for e in events}
    def stored_covis(splits):
        return {s:{k:read(s,k) for k in covisitation.NAMES} for s in splits}
    with ExitStack() as stack:
        stack.enter_context(patch.object(item_counts,"load_count_tables",lambda:None))
        stack.enter_context(patch.object(item_counts,"leave_user_out_counts",stored_counts))
        stack.enter_context(patch.object(covisitation,"build_eval",stored_covis))
        if static:
            names = tuple(k for k in FINETUNE_EXTRAS if not k.startswith("pre_"))
            added = [k for k in names if k not in RANKER_INPUTS]
            if len(names)!=31 or len(added)!=14:
                raise ValueError("The published fine-tune input family changed")
            stack.enter_context(patch.object(finetune_extras,"FINETUNE_EXTRAS",names))
            stack.enter_context(patch.object(finetune_extras,"encoder_columns",lambda _: {}))
        proof = {}
        for s,columns in finetune_extras.build_finetune_extras().items():
            save_inputs(cache,s,columns,False)
            if static:
                rows = int(read_feeds(s)["M"].sum())
                proof[s] = dict(candidates=rows,sha256={k:digest(cache/s/(k+".npy")) for k in added})
                print(f"Verified {len(columns)} native static fine-tune columns for {s}, {rows:,} rows",flush=True)
        if static:
            marker = RUN/"cpu/finetune-static.json"
            pending = marker.with_suffix(".pending")
            pending.write_text(json.dumps(proof,indent=2)+"\n")
            pending.replace(marker)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("counts","static","build"))
    action = p.parse_args().action
    if action=="counts":
        prepare_counts(path("data.feature_cache"))
    else:
        build(static=action=="static")
