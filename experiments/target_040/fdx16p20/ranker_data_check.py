"""Compare all materialized native and host-loaded batch fields on real competition feeds."""
import argparse
from dataclasses import fields
import json
from pathlib import Path

import numpy as np
import torch
from avito_ranker.data import loader
from avito_ranker.model.config import load_recipe
from avito_ranker.model.inputs import InputView

from .ranker_data import host_split


def audit(view_name,device):
    config = load_recipe("popularity_light" if view_name == "exposure" else view_name)
    view = config.view
    if view_name == "exposure":
        view = InputView(tuple(c for c in view.columns if c.file == "xp_imp_c50"))
    assert view.n_inputs > 0
    original = loader.load_split("val", view, device)
    host = host_split("val", view, device, resident=True)
    rng = np.random.default_rng(615)
    rows = np.unique(np.r_[rng.choice(original.n_feeds, size=208, replace=False), 0, original.n_feeds-1,
                           original.history_lengths.argmin(), original.feed_sizes.argmin(), original.feed_sizes.argmax()])
    probabilities = rng.random(original.n_feeds, dtype=np.float32)
    original.set_domain_mix(probabilities)
    host.set_domain_mix(probabilities)
    checks = set()
    for batch_ids in original.plan_batches(rows, max_candidates=10000):
        native_batch = original.gather(batch_ids)
        host_batch = host.gather(batch_ids)
        for f in fields(native_batch):
            a, b = getattr(native_batch, f.name), getattr(host_batch, f.name)
            if a is None:
                assert b is None
            else:
                torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True, check_dtype=True)
                checks.add(f.name)
    record = dict(split="val", input_view=view_name, input_columns=view.n_inputs, sampled_feeds=len(rows),
                  candidates=int(original.feed_sizes[rows].sum()),
                  history_events=int(original.history_lengths[rows].sum()), bit_equal_fields=sorted(checks),
                  host_rows_resident=True,device=device)
    Path(__file__).with_name("ranker-" + view_name + "-data-check.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("view", choices=["exposure", "full", "popularity_light"])
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=parser.parse_args()
    audit(args.view,args.device)
