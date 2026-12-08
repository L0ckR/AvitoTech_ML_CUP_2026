"""Independently check published source views, chronological donor files and relative ranks."""
import hashlib
import json

import numpy as np
import torch

from . import features as ft
from .. import evaluate as ev, train
from ..train_collab.probe_data import original
from ..v9_stream import data


def verify(split):
    record=json.loads((ft.HERE/f"inputs-{split}.json").read_text())
    cardname="build.json" if split=="val" else "build-test.json"
    seq_card=json.loads((ft.seq.HERE/cardname).read_text())
    count_card=json.loads((ft.counts.HERE/cardname).read_text())
    assert seq_card["latest_donor_time"]<seq_card["earliest_query_time"]
    assert count_card["latest_donor_time"]<count_card["earliest_query_time"]
    count_hash,seq_hash,keys_hash=(hashlib.sha256() for _ in range(3))
    for row in record["parts"]:
        part=row["part"]
        sh=train.Shard(split,part)
        typed=np.load(ft.counts.WORK/f"{split}-{part:03d}.npy",mmap_mode="r")
        cov=np.load(ft.seq.WORK/f"{split}-{part:03d}.npy",mmap_mode="r")
        keys=np.column_stack((np.repeat(sh.feed,sh.size),sh.iid)).astype("<i4")
        for digest,arr in ((count_hash,typed),(seq_hash,cov),(keys_hash,keys)):
            digest.update(np.ascontiguousarray(arr).view("u1"))
    assert count_hash.hexdigest()==count_card["feature_sha256"]
    assert seq_hash.hexdigest()==seq_card["feature_sha256"]
    assert keys_hash.hexdigest()==count_card["query_order_sha256"]
    sh,ds=data.prepare(split,0,train.vectors(split),"cpu")
    x=ft.matrix(sh)
    np.testing.assert_array_equal(x[:,:10].astype("f2").view("u2"),ds.xt[:,8:18].numpy().view("u2"))
    raw=original(split,0)
    np.testing.assert_array_equal(x[:,21:24],np.log1p(raw[:,:3]))
    np.testing.assert_array_equal(x[:,10:15],np.log1p(raw[:,3:]))
    np.testing.assert_array_equal(x[:,-3:],ft.trajectory.read_matrix(sh))
    for start,end in zip(sh.offset[:-1],sh.offset[1:]):
        size=end-start
        t,c=raw[start:end,3].astype("f8"),raw[start:end,0]
        diff=t-t.mean()
        z=diff/(np.sqrt(np.sum(diff*diff)/size)+1e-9)
        refz=np.sign(z)*np.log1p(np.abs(z))
        # Count strictly smaller/equal values directly to check zero-based average ties.
        ref_rank=((c[:,None]>c).sum(1)+((c[:,None]==c).sum(1)-1)/2)/(size-1) if size>1 else np.array([.5])
        np.testing.assert_allclose(x[start:end,24],refz,atol=4e-7,rtol=0)
        np.testing.assert_array_equal(x[start:end,25],t-t.max())
        np.testing.assert_array_equal(x[start:end,26],ref_rank.astype("f4"))
    return dict(native_donor_keys_sha=keys_hash.hexdigest(),count_source_sha=count_hash.hexdigest(),
                sequence_source_sha=seq_hash.hexdigest(),complete_donor_rows=record["rows"],
                latest_donor=count_card["latest_donor_time"],first_query=count_card["earliest_query_time"],
                verified_shard=0,verified_rows=len(x),verified_feeds=len(sh),feature_sha=ft.sha(x),
                canonical_v9_context_exact=True,relative_3_sha=ft.sha(x[:,24:27]),
                relative_rank_all_pairwise_verified=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    note={split:verify(split) for split in ("val","test")}
    ev.write_report(ft.HERE/"feature-parity.json",dict(fields=ft.NAMES,splits=note))
    print(note,flush=True)
