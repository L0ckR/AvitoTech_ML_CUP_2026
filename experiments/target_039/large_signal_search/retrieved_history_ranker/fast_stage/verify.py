"""Time and verify complete and masked packing against the actual train-000 implementation."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import torch

from .pack import prepare_cpu,to_device,normalization_ids,available_rows
from .profile import HERE,measure,residency
from ..history import compact_vectors,load_shard
from ...sequential_transducer.data import parts,vectors,Shard
from ...sequential_transducer.batches import GPUBlock


def main():
    torch.set_num_threads(1);bank=vectors('train');s=load_shard('train',0)
    excluded=np.unique(np.concatenate([np.load(f'/tmp/avito-sequential-transducer/val/{k:03d}/uid.npy') for k in parts('val')]))
    eligible=np.flatnonzero(~np.isin(s.uid,excluded[excluded>0]));ids=normalization_ids(eligible)
    cost={}; rec=dict(cache_fraction_before=residency(bank),norm_feeds=len(ids),phases=cost)
    partial=measure('actual_512_two_workers',lambda:prepare_cpu(s,bank,selected=ids),cost)
    pblock,ptab=to_device(partial,'cpu');used=available_rows(partial[0],ids)
    ref,rlut=measure('canonical_full',lambda:compact_vectors(s,bank),cost)
    refblock=GPUBlock(ref,'cpu');np.testing.assert_array_equal(rlut[used],ptab[used].numpy())
    for k in ('idx','hidx','global_rows'):
        np.testing.assert_array_equal(getattr(ref,k),getattr(partial[0],k))
    for offset in range(0,len(ids),32):
        rows=ids[offset:offset+32];a=pblock.batch(rows);b=refblock.batch(rows)
        for name in a:np.testing.assert_array_equal(a[name].numpy(),b[name].numpy())
    invalid=next(i for i in range(len(s)) if i not in set(ids.tolist()))
    try:pblock.batch([invalid])
    except ValueError:pass
    else:raise AssertionError('Unmaterialized feed was accepted')
    with TemporaryDirectory(dir='/tmp/avito-retrieved-history-ranker') as cache:
        full=measure('full_two_workers_and_cache_write',lambda:prepare_cpu(s,bank,cache_dir=cache),cost)
        for k in ('idx','hidx','global_rows'):
            np.testing.assert_array_equal(getattr(ref,k),getattr(full[0],k))
        np.testing.assert_array_equal(rlut,full[1]);del full
        hit=measure('full_cache_hit_index_and_map',lambda:prepare_cpu(s,bank,cache_dir=cache),cost)
        copy=measure('full_cache_hit_cpu_copy',lambda:hit[1].copy(),cost)
        np.testing.assert_array_equal(rlut,copy)
    rec.update(total_feeds=len(s),partial_candidate_rows=int(s.size[ids].sum()),partial_history_events=int(s.hlen[ids].sum()),
               full_keys=len(rlut),partial_keys=len(used),checked_full_vectors=len(rlut),checked_partial_vectors=len(used),
               canonical_indices_identical=True,all_selected_cpu_batch_fields_identical=True,unsupported_feed_rejected=True)
    (HERE/'verified.json').write_text(json.dumps(rec,indent=2)+'\n'); print('verified',len(used),len(rlut),flush=True)

if __name__=='__main__':main()
