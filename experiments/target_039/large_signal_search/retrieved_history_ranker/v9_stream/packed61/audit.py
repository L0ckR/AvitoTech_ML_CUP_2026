"""Real CPU forward/backward, reload and deterministically replay a packed native v9 AdamW group."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from . import worker as w
from ...performance_audit.packing import bench,group,schedule


def run():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    recipe,full,counts,visits,rows,_=w.specification()
    if not np.all(counts[:64].sum()==recipe['epoch_steps'][0]):raise ValueError('Incorrect first epoch')
    records=w.read(schedule.HERE/'stage.json')['parts']
    source={r['part']:r['samples']['random']['native_sha'] for r in records}
    lib,native,*_=w.learn.sources()
    args=SimpleNamespace(device='cpu',micro_feeds=128,micro_slots=14000)
    packed=[]
    local_feeds=[]
    for first in (0,8):
        parts=[];feed=[]
        for k in full[first:first+8]:
            ds,key=bench.load_part('random',k,source[k])
            parts.append(ds);feed.append(key['feed'].numpy())
        merged=group.concatenate(parts)
        # Native feature and mask equality across multi-shard coordinate offsets.
        for i,ds in enumerate(parts):
            ids=np.arange(0,len(ds.M),17)
            group.check_fields(ds.gather(ids,with_pos=True),merged.gather(i*len(ds.M)+ids,with_pos=True))
        packed.append(merged); local_feeds.append(np.concatenate(feed))
    start=monotonic()
    model,opt=w.make_model('cpu')
    seeds61_state={k:v.detach().clone() for k,v in model.state_dict().items()}
    torch.manual_seed(23)
    if w.same_weights(w.data.source_model().state_dict(),seeds61_state):raise ValueError('Seed did not affect model')
    ds,ds2=packed;eligible=np.arange(ds.n);eligible2=np.arange(ds2.n)
    w.learn.statistics(model.eval(),ds,np.arange(64),args)
    first=w.learn_group(ds,eligible,0,model,opt,0,recipe['total_steps'],args,lib)
    at=first['updates']
    all_steps=[at,len(w.batch_order(ds2,eligible2,8))]
    all_feeds=[ds.n,ds2.n]
    all_rows=[int(ds.M_np.sum()),int(ds2.M_np.sum())]
    row=dict(index=8,parts=full[:8],steps=at,feeds=ds.n,candidates=all_rows[0],**first)
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        w.publish(folder,dict(index=8,step=at,recipe=recipe,records=[row],model=model.state_dict(),optimizer=opt.state_dict()))
        native_receipt=w.ev.sha(folder/'resume.pt')
        second=w.learn_group(ds2,eligible2,8,model,opt,at,recipe['total_steps'],args,lib)
        fresh,opt2=w.make_model('cpu')
        saved=w.load(folder/'resume.pt')
        begin,step,_=w.restore(saved,recipe,full,all_steps,all_feeds,all_rows,fresh,opt2)
        if (begin,step)!=(8,at):raise ValueError('Wrong committed prefix on restart')
        repeated=w.learn_group(ds2,eligible2,8,fresh,opt2,step,recipe['total_steps'],args,lib)
        if second!=repeated or not w.same_weights(fresh.state_dict(),model.state_dict()):
            raise ValueError('Replay of interrupted second group changed the state')
        for slot,v in opt.state_dict()['state'].items():
            for field,tensor in v.items():torch.testing.assert_close(tensor,opt2.state_dict()['state'][slot][field],rtol=0,atol=0)
        before=saved['index']
        saved['index']+=8
        try:w.restore(saved,recipe,full,all_steps,all_feeds,all_rows,fresh,opt2)
        except ValueError:pass
        else:raise ValueError('Duplicated progress was accepted')
        saved['index']=before
        w.boundary_derived(folder,saved)
        if w.ev.sha(folder/'resume.pt')!=native_receipt:raise ValueError('Lost committed state on receipt repair')
    actual_epoch1=0
    # Independent native source batcher on all 512 eligible source shards.
    full_meta,_=schedule.load_metadata()
    for begin in range(0,512,8):
        chunk=full_meta[begin:begin+8]
        sizes=np.concatenate([r['size'] for r in chunk]);elig=np.flatnonzero(np.concatenate([r['mask'] for r in chunk]))
        batches=native.SplitData.batches(SimpleNamespace(M_np=sizes),elig,rng=np.random.default_rng(61*137+begin))
        if len(batches)!=counts[begin//8] or not np.array_equal(np.sort(np.concatenate(batches)),elig):
            raise ValueError('First epoch grouping formula differs from the actual native batches')
        actual_epoch1+=len(batches)
    note=dict(seed=61,all10_epoch_updates=recipe['epoch_steps'],overall_cosine_horizon=recipe['total_steps'],
              physical_max_feeds=128,physical_max_slots=14000,actual_first_epoch_native_updates=actual_epoch1,
              first_epoch_source_feeds=int(visits[:64].sum()),source_feeds_at128=int(visits[:16].sum()),
              source_rows_at128=int(rows[:16].sum()),updates_at128=int(counts[:16].sum()),ordinal_plan_sha=recipe['plan_sha'],
              original_git_blobs=recipe['native_source'],protocol_sha=recipe['protocol_sha'],test_group_feeds=all_feeds,
              test_group_candidates=all_rows,sampled_groups=[full[:8],full[8:16]],cpu_updates_contiguous=all_steps,
              replayed_updates=second['updates'],replayed_model_and_adamw_bitwise=True,separate_from_initial_seed23=True,
              checked_real_feed_ids=[w.learn.digest(np.asarray(ids,'<i4')) for ids in local_feeds],
              native_outputs_and_masks_bitwise=True,duplicate_restart_rejected=True,seconds=monotonic()-start)
    w.ev.write_report(w.HERE/'audit.json',note)
    print(note,flush=True)


if __name__=='__main__':run()
