"""Exercise real F6 optimizer recovery, cooldown and exact label-independent serving."""
from copy import deepcopy
import hashlib
from types import SimpleNamespace

import numpy as np
import torch

from . import worker as w
from ...architecture_recipe_audit import pilot
from ... import evaluate as ev


def digest(state, output=None):
    out=hashlib.sha256() if output is None else output
    if isinstance(state,dict):
        for key in sorted(state,key=str):out.update(str(key).encode());digest(state[key],out)
    elif isinstance(state,(list,tuple)):
        for x in state:digest(x,out)
    elif isinstance(state,torch.Tensor):out.update(state.detach().cpu().contiguous().numpy().tobytes())
    else:out.update(repr(state).encode())
    return out.hexdigest()


def main():
    torch.set_num_threads(1);ds=pilot.source()[0]
    recipe,order,schedule,feeds,rows,excluded=w.plan();total=recipe['steps']
    cfg=SimpleNamespace(micro_feeds=12,micro_slots=1024,device='cpu')
    eligible=np.arange(len(ds.M_np));logical=ds.batches(eligible,shuffle=True,rng=np.random.default_rng(93))
    ids=next(x[:9] for x in logical if len(x)>=9)
    model,opts=w.members('cpu');model.train();torch.manual_seed(437)
    first=w.update(model,opts,ds,ids,0,total,cfg)
    saved=deepcopy(w.training.new_state(model,opts,recipe,0,1,[]));baseline=w.JOB/'recovery-audit.pt'
    w.learn.atomic_pt(baseline,saved);warm=digest(model.state_dict())
    for step in (1,round(.8*total),total-1):
        # The last two indices exercise the scheduling boundary; the checkpoint has just one optimizer step.
        fresh,restored=w.members('cpu');w.training.load_into(w.packed.load(baseline),fresh,restored);fresh.train()
        left,lopts=w.members('cpu');w.training.load_into(deepcopy(saved),left,lopts);left.train()
        torch.manual_seed(438);a=w.update(left,lopts,ds,ids,step,total,cfg)
        torch.manual_seed(438);b=w.update(fresh,restored,ds,ids,step,total,cfg)
        if a!=b or digest(left.state_dict())!=digest(fresh.state_dict()) or digest([x.state_dict() for x in lopts])!=digest([x.state_dict() for x in restored]):
            raise ValueError('Model or optimizer did not reproduce after an actual disk round trip')
    cool=round(.8*total);expected={0:(.001/500,.5,False),499:(.001,.5,False),cool:(.001,.5,True)}
    for step,(lr,aux,phase) in expected.items():
        a,b,c=w.rates(step,total);assert abs(a-lr)<1e-15 and abs(b-aux)<1e-15 and phase==c
    lr,aux,phase=w.rates(total-1,total);assert 3e-5<lr<3.01e-5 and .1<aux<.1001 and phase
    # Score the actual held input twice, replacing the training-only fields.
    model.eval();model.infer_domain=1
    batch=ds.gather(ids);batch.pop('y',None);batch.pop('pos',None);batch.pop('dom',None)
    with torch.no_grad():
        reference=model(batch)
        different=dict(batch,y=(~batch['cmask']).to(torch.float32),pos=torch.full_like(batch['cmask'],17,dtype=torch.int64))
        changed=model(different)
    torch.testing.assert_close(reference,changed,rtol=0,atol=0)
    if len(order)!=5120 or int(sum(feeds))!=31440520 or int(sum(rows))!=2461537940:raise ValueError('Wrong full program coverage')
    ev.write_report(w.HERE/'runtime-audit.json',dict(optimizer_roundtrip_replays=3,restored_weights_sha=warm,
            train_objectives=first,batch_feeds=len(ids),batch_candidates=int(ds.M_np[ids].sum()),params=sum(p.numel() for p in model.parameters()),
            rows_in_ten_unmixed_epochs=int(sum(rows)),visits_in_ten_unmixed_epochs=int(sum(feeds)),total_logical_updates=total,
            train_buyer_exclusion_count=len(excluded),epoch_steps=np.array(schedule).reshape(10,64).sum(1).tolist(),
            normalized_serving_invariant_to_labels_and_position=True,last_lr_aux=[lr,aux],protocol_sha=recipe['protocol_sha']))
    print('F6 optimizer replay and schedule passed',total,flush=True)


if __name__=='__main__':main()
