"""Check a single 501 GRU update against the pinned constructor and real early train rows."""
import ast
import hashlib
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace

import numpy as np
import torch

from ... import evaluate as ev, train
from ...performance_audit.v9_cpu import sources
from ...population.build import atomic_json
from .. import data
from .model import FIRST_SCORED_TRAIN, batch_with_trajectory, optimizers, ranker

HERE=Path(__file__).resolve().parent
ARCHIVE=Path('/tmp/avito-grouped-adaptation-aeb69-src.tar.gz')
SOURCE={'lab/nn/train.py':'0e982b0ab92e795fb8a0b821d686df478ced50b7',
        'lab/nn/logs/v23_gru_pre2s_s501.json':'9d8271be6e6af7751b7df4bcef11860f7fcc66b3',
        'lab/nn/run_final10.sh':'03951c499493c935b1a7b77589770dd2705d6f94'}


def original():
    files={}
    with tarfile.open(ARCHIVE,'r:gz') as archive:
        root=archive.next().name
        for name,expected in SOURCE.items():
            blob=archive.extractfile(root+'/'+name).read()
            if hashlib.sha1(f'blob {len(blob)}\0'.encode()+blob).hexdigest()!=expected:
                raise ValueError(f'Unexpected upstream source {name}')
            files[name]=blob
    log=json.loads(files['lab/nn/logs/v23_gru_pre2s_s501.json'])
    a=SimpleNamespace(**log['args'])
    assert a.seed==501 and a.init=='' and a.arch=='gru' and a.xt=='cvnd_pre2s'
    tree=ast.parse(files['lab/nn/train.py'])
    # Evaluate the exact upstream presets and constructor in isolation from its monolithic CUDA trainer.
    ns={}
    for node in tree.body:
        if isinstance(node,ast.Assign) and ast.unparse(node.targets[0]).startswith('XT_'):
            exec(compile(ast.Module([node],[]),'upstream presets','exec'),ns)
    view=ns['XT_PRESETS'][a.xt]
    build=next(n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and
               n.func.id=='Ranker' and any(k.arg=='n_dense' for k in n.keywords))
    lib=sources()[0]
    kw=dict(a=a,Ranker=lib.Ranker,N_DENSE=lib.N_DENSE,xt_names=view,id_buckets=a.id_buckets,
            xt_rel=[view.index(k) for k in ns['XT_REL'][a.xt]],xt_relonly=[view.index(k) for k in ns['XT_RELONLY'][a.xt]],
            xt_idcols=[j for j,k in enumerate(view) if k.startswith(('seq_cv','it_hist'))])
    return eval(compile(ast.Expression(build),'upstream constructor','eval'),kw),log


def prior_feeds(shard):
    pos=np.add.reduceat(np.maximum(shard.target,0),shard.offset[:-1])
    ok=(shard.timestamp<FIRST_SCORED_TRAIN)&(shard.hlen>=16)&(pos>0)
    ids=[]
    for lo,hi in ((10,49),(51,119),(120,200)):
        g=np.flatnonzero(ok&(shard.size>=lo)&(shard.size<=hi))
        assert len(g)>=2
        ids.extend(g[np.lexsort((shard.feed[g],shard.timestamp[g]))[:2]])
    return np.array(ids,'i8')


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(501)
    upstream,log=original()
    torch.manual_seed(501)
    model=ranker()
    assert upstream.cfg==model.cfg and list(upstream.state_dict())==list(model.state_dict())
    assert all(torch.equal(upstream.state_dict()[k],v) for k,v in model.state_dict().items())
    source_file=data.train.WORK/'v9-stream/v9-adam23-gpu/16.pt'
    legacy=torch.load(source_file,map_location='cpu',weights_only=True)['model']
    target=model.state_dict()
    differences=dict(missing=sorted(target.keys()-legacy.keys()),unused=sorted(legacy.keys()-target.keys()),
                     shape_mismatch={k:[list(legacy[k].shape),list(target[k].shape)] for k in sorted(target.keys()&legacy.keys())
                                     if legacy[k].shape!=target[k].shape})
    if not (differences['missing'] and differences['shape_mismatch']):raise ValueError('Unexpected v9 state parity')
    raw,ds=data.prepare('train',264,train.vectors('train'),'cpu')
    ids=prior_feeds(raw)
    b=batch_with_trajectory(ds.gather(ids,with_pos=True),raw)
    assert b['xt'].shape[-1]==34 and not b['xt'][...,28:].any()
    rejected=False
    try:
        late=int(np.flatnonzero(raw.timestamp>=FIRST_SCORED_TRAIN)[0])
        batch_with_trajectory(ds.gather(np.array([late]),with_pos=True),raw)
    except ValueError as e:
        rejected='needs the staged' in str(e)
    if not rejected: raise AssertionError('Late samples require correct feature availability')
    mask=b['cmask']
    def inference(m,batch):
        m.eval()
        with torch.no_grad():
            return m(batch,m.dense(batch),use_pos=False)[mask].clone()
    initial=inference(model,b)
    np.testing.assert_array_equal(initial,inference(upstream,b))
    dense=model.dense(b)
    assert dense.shape[-1]==104 and torch.isfinite(dense[mask]).all()
    mean=dense[mask].double().mean(0)
    sd=dense[mask].double().std(0,unbiased=False)
    model.set_norm(mean.float(),sd.float())
    initial=inference(model,b)
    model.train()
    rng=501
    torch.manual_seed(rng)
    score=model(b,model.dense(b),use_pos=True)
    lib=sources()[0]
    primary=lib.listwise_loss(score,b['y'],mask,norm='feed',denom=512)
    weights=b['dom'][:,0]
    tgt=(-b['pos'].float()/10.).masked_fill(~mask,-1e4).softmax(1)*mask
    aux=(-(tgt*model.aux_out.masked_fill(~mask,-1e4).log_softmax(1)).sum(1)*weights).sum()/weights.sum().clamp_min(1e-6)
    independent_ce=torch.stack([-(torch.log_softmax(score[n,m],0)*b['y'][n,m]).sum()/b['y'][n,m].sum()
                                for n,m in enumerate(mask)]).sum()/512
    torch.testing.assert_close(independent_ce,primary,rtol=1e-6,atol=1e-7)
    loss=primary+.5*aux
    opt=optimizers(model,lr=.002/500)
    loss.backward()
    tracked=['gru.weight_ih_l0','gru.weight_hh_l0','gru.weight_ih_l0_reverse','gru.weight_hh_l0_reverse']
    pars=dict(model.named_parameters())
    norms={k:float(pars[k].grad.norm()) for k in tracked}
    family_norms={k:float(sum(p.grad.square().sum() for n,p in pars.items()
               if n.startswith(k) and p.grad is not None).sqrt()) for k in ('retr.','head.','aux_head.')}
    if not all(np.isfinite(x) and x>0 for x in (*norms.values(),*family_norms.values())):
        raise ValueError('Missing or non-finite GRU, retrieval or readout gradient')
    before={k:pars[k].detach().clone() for k in tracked}
    preclip=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
    for optimizer in opt:optimizer.step()
    changed={k:float((pars[k].detach()-before[k]).abs().max()) for k in tracked}
    if not all(v>0 for v in changed.values()):raise ValueError('GRU optimizer did not move both directions')
    trained=inference(model,b)
    altered=dict(b,y=b['y'].flip((1,)),pos=b['pos'].flip((1,)))
    assert torch.equal(trained,inference(model,altered)) and not torch.equal(initial,trained)
    # Same cfg/state checkpoint portability as the original trainer.
    buf=io.BytesIO();torch.save(dict(cfg=model.cfg,state_dict=model.state_dict()),buf);buf.seek(0)
    saved=torch.load(buf,weights_only=True,map_location='cpu')
    clone=lib.Ranker(**saved['cfg'])
    clone.load_state_dict(saved['state_dict'],strict=True)
    assert torch.equal(trained,inference(clone,b))
    # The trajectory-free control is available on every source date from existing data.
    ablated=ranker(trajectory=False);late_batch=ds.gather(np.array([late]),with_pos=True)
    z=ablated(late_batch,ablated.dense(late_batch),use_pos=False)[late_batch['cmask']]
    assert ablated.cfg['n_dense']==95 and torch.isfinite(z).all()
    result=dict(original_pinned_files=SOURCE,original_cfg=model.cfg,original_log={k:log[k] for k in ('best_step','val_ndcg','train_minutes')},
                original_last_update=log['history'][-1]['step'],learned_params=sum(p.numel() for p in model.parameters()),
                module_state_parity=True,initial_score_parity=True,shape_vs_existing_v9=differences,
                compared_v9_source_sha256=ev.sha(source_file),snapshot_guard=True,
                source_shard=264,feeds=raw.feed[ids].tolist(),feed_timestamps=raw.timestamp[ids].tolist(),
                candidates=raw.size[ids].tolist(),history_lengths=raw.hlen[ids].tolist(),positives=int(b['y'][mask].sum()),
                pre2_cutoff_msk_epoch=FIRST_SCORED_TRAIN,real_candidates=int(mask.sum()),dense_width=int(dense.shape[-1]),
                source_lr=.002/500,optimizer_groups=[len(g['params']) for o in opt for g in o.param_groups],
                click_loss=float(primary.detach()),position_loss=float(aux.detach()),preclip_gradient_norm=preclip,
                gru_gradient_norm=norms,other_gradient_norm=family_norms,gru_max_weight_change=changed,
                score_max_change_after_step=float((trained-initial).abs().max()),labels_position_erasure_inference_bit_exact=True,
                checkpoint_roundtrip_bit_exact=True,unavailable_trajectory_rejected=True,
                no_trajectory_control=dict(dense=95,later_real_candidates=int(len(z))),
                device='cpu',threads=torch.get_num_threads(),protocol_sha256=ev.sha(HERE/'protocol.md'))
    atomic_json(HERE/'check.json',result)
    print(result['real_candidates'],result['learned_params'],norms,changed,flush=True)


if __name__=='__main__':
    main()
