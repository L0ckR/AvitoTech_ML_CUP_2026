"""Materialize and verify complete native slates for the bounded CPU packing benchmark."""
import resource
from time import perf_counter

import numpy as np
import torch

from ... import evaluate as ev, train
from ...collab_input import pair
from ...v9_stream import data, learn
from . import group
from .schedule import HERE, plan_parts

WORK = train.WORK/"v9-packing-audit"
FEEDS_PER_PART = 64


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    WORK.mkdir(exist_ok=True)
    blocked = pair.excluded_buyers()
    bank = train.vectors("train")
    parts = []
    for part in plan_parts()[:16]:
        start = perf_counter()
        shard, orig = data.prepare("train",part,bank,"cpu")
        eligible = np.flatnonzero(~np.isin(shard.uid,blocked))
        selection = dict(random=np.sort(np.random.default_rng(7331+part).choice(eligible,FEEDS_PER_PART,replace=False)),
                         tail=eligible[shard.size[eligible]>288])
        samples = {}
        for name,chosen in selection.items():
            fields, candidate = group.select(orig, chosen)
            slim = group.native(fields)
            for ids in np.array_split(np.arange(len(chosen)),8):
                full_batch = orig.gather(chosen[ids],with_pos=True)
                small_batch = slim.gather(ids,with_pos=True)
                np.testing.assert_array_equal(candidate[small_batch["ci"].numpy()],full_batch["ci"].numpy())
                np.testing.assert_array_equal(chosen[small_batch["fidx"].numpy()],full_batch["fidx"].numpy())
                group.check_fields(full_batch, small_batch)
            keys = dict(local_feed=torch.from_numpy(chosen), feed=torch.from_numpy(shard.feed[chosen]),
                        local_candidate=torch.from_numpy(candidate), item=torch.from_numpy(shard.iid[candidate]))
            dest = WORK/f"{name}-{part:03d}.pt"
            learn.atomic_pt(dest,dict(fields=fields,keys=keys))
            samples[name] = dict(feeds=len(chosen), candidates=len(candidate), history=slim.n_hist,
                                 sample_native_tensor_bytes=group.native_bytes(slim), native_sha=ev.sha(dest))
        record = dict(part=part, samples=samples, full_rows=orig.n_hist+len(orig.c_emb),
                      full_native_tensor_bytes=group.native_bytes(orig), seconds_including_all_features=perf_counter()-start)
        parts.append(record)
        print(part, len(candidate), round(record["seconds_including_all_features"],2), flush=True)
        del orig, shard, slim, fields, keys, full_batch, small_batch
    ev.write_report(HERE/"stage.json",dict(parts=parts, buyer_overlap=0, all_unmasked_native_values_bitwise_exact=True,
                    native_rss_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))


if __name__ == "__main__":
    main()
