"""Probe native representation, history length and list equivariance on one untouched real feed."""
from dataclasses import replace
import json
import numpy as np
import torch

from .. import evaluate as ev, train
from ..collab_input.adapter import expand_model
from ..performance_audit.source_holdout import compact, v9 as holdout
from ..v9_stream import data, learn
from ..v9_stream.gru501.model import ranker
from .pilot import HERE, f6_model


def unit(raw, seen, produced):
    raw_norm=raw[seen].norm(dim=-1)
    valid=raw_norm>.001
    observed=produced[seen][valid].norm(dim=-1)
    err=(produced[seen]-raw[seen]/raw_norm.clamp_min(.001)[:,None]).abs().max()
    torch.testing.assert_close(observed,torch.ones_like(observed),rtol=0,atol=2e-6)
    assert err<5e-7
    if (~valid).any():
        assert produced[seen][~valid].count_nonzero()==0
    return dict(real=int(valid.sum()),zero=int((~valid).sum()),raw_norm_min=float(raw_norm[valid].min()),
                raw_norm_median=float(raw_norm[valid].median()),raw_norm_max=float(raw_norm[valid].max()),
                unit_norm_min=float(observed.min()),unit_norm_max=float(observed.max()),max_reconstruction_error=float(err))


def order(width,valid):
    return torch.cat([torch.arange(valid-1,-1,-1),torch.arange(valid,width)])


def changed(new,original):
    d=(new-original).abs()
    return dict(max_abs_logits=float(d.max()),mean_abs_logits=float(d.mean()),
                different_argmax=int(new.argmax()!=original.argmax()))


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    sh,ds=holdout.prepared()
    j=int(np.flatnonzero((sh.hlen>=240)&(sh.size>=55)&(sh.size<100)&(sh.uid!=0))[0])
    ids=np.array([j])
    m,h=int(sh.size[j]),int(sh.hlen[j])
    raw=ds.gather(ids)
    raw['pos']=torch.zeros_like(raw['cmask'],dtype=torch.float)
    graph_sh,block,lut,graph10=compact.prepared()
    np.testing.assert_array_equal(sh.feed,graph_sh.feed)
    batch=compact.convert(block,graph10)(ids,lut)
    np.testing.assert_array_equal(sh.iid[sh.offset[j]:sh.offset[j+1]],graph_sh.iid[batch.candidate_row[batch.candidate_mask].numpy()])
    native23=learn.ROOT/'v9-adam23-gpu'/'512.pt'
    grucpu=learn.ROOT/'gru501-cvnd-cpu'/'cpu.pt'
    state23=torch.load(native23,map_location='cpu',weights_only=True)
    stategru=torch.load(grucpu,map_location='cpu',weights_only=True)
    models={'native23':data.source_model(),'GRU501_cpu38':ranker(trajectory=False)}
    models['native23'].load_state_dict(state23['model'],strict=True)
    models['GRU501_cpu38'].load_state_dict(stategru['model'],strict=True)
    torch.manual_seed(93)
    models['F6_seed93_at_initialization']=f6_model()
    models['F6_seed93_at_initialization'].set_norm(state23['model']['f_mean'],state23['model']['f_std'])
    report=dict(feed_id=int(sh.feed[j]),candidates=m,history=h,source_panel_feeds=len(sh),
                source_panel_history_gt128=int((sh.hlen>128).sum()),source_panel_original_events=int(sh.hlen.sum()),
                source_panel_events_after_128=int(np.maximum(sh.hlen.astype('i4')-128,0).sum()),
                native23_step=int(state23['step']),GRU501_cpu_step=int(stategru['step']),
                native23_checkpoint_sha=ev.sha(native23),GRU501_checkpoint_sha=ev.sha(grucpu),arms={})
    checked=dict(raw)
    models['native23'].dense(checked)
    report['actual_vectors']=dict(candidate=unit(raw['ce_raw'],raw['cmask'],checked['ce']),
                                  history=unit(raw['he_raw'],raw['hmask'],checked['he']),
                                  user=unit(raw['ue_raw'],torch.tensor([True]),checked['un']))
    for a1,a2 in ((checked['ce'][0,:m],batch.candidate_unit[0,:m]),(checked['he'][0,:h],batch.history_unit[0,:h]),
                  (checked['un'],batch.user_unit)):
        torch.testing.assert_close(a1,a2,atol=1e-7,rtol=0)
    report['graph_native_units_identical_within']=1e-7
    for key,model in models.items():
        model.eval()
        model.infer_domain=1
        def score(b): return model(b,model.dense(b),use_pos=True)[0,:m]
        regular=score(dict(raw))
        perm=order(raw['cmask'].shape[1],m)
        cand_keys=('ci','ce_raw','ccat','cf','cmiss','cmask','xt','pos')
        opposite={k:v[:,perm] if k in cand_keys else v for k,v in raw.items()}
        reversed_candidates=score(opposite).flip(0)
        flipped=score(dict(raw,pos=torch.arange(raw['cmask'].shape[1])[None,:].float().flip(1)))
        hist_order=order(raw['hmask'].shape[1],h)
        rh={k:v[:,hist_order] if k in ('he_raw','hmask','hemb_ok','hcat','het','hes') else v for k,v in raw.items()}
        reversed_history=score(rh)
        ds.max_hist=128
        b=ds.gather(ids)
        b['pos']=raw['pos']
        tail=score(b)
        ds.max_hist=256
        torch.testing.assert_close(regular,flipped,atol=0,rtol=0)
        torch.testing.assert_close(regular,reversed_candidates,atol=4e-4,rtol=0)
        assert not torch.equal(regular,tail) and not torch.equal(regular,reversed_history)
        report['arms'][key]=dict(params=sum(p.numel() for p in model.parameters()),external=28,dense=len(model.f_mean),
                                 candidate_order=changed(reversed_candidates,regular),position=changed(flipped,regular),
                                 history_reversed=changed(reversed_history,regular),history_128=changed(tail,regular))
    for seed in (42,666):
        path=train.WORK/'graph-epoch-states'/f'start-{seed}-512.pt'
        state=torch.load(path,map_location='cpu',weights_only=True)
        model=expand_model(train.new_model()).eval()
        model.load_state_dict(state['model'],strict=True)
        model.inference_domain=1
        assert state['recipe']['model_config']==model.config.to_dict()
        def score(b): return model(b)[0,:m]
        regular=score(batch)
        cand=('candidate_mask','candidate_row','candidate_embedding','candidate_unit','candidate_no_embedding',
              'candidate_category','candidate_numeric','inputs','target','position')
        perm=order(batch.candidate_mask.shape[1],m)
        cb=replace(batch,**{k:getattr(batch,k)[:,perm] for k in cand})
        inv=score(cb).flip(0)
        pos=score(replace(batch,position=torch.arange(batch.position.shape[1])[None,:].float().flip(1)))
        hist=('history_mask','history_unit','history_has_embedding','history_category','history_event_type','history_event_source')
        permh=order(batch.history_mask.shape[1],h)
        rev=score(replace(batch,**{k:getattr(batch,k)[:,permh] for k in hist}))
        part=score(replace(batch,history_length=batch.history_length.clamp_max(128),**{k:getattr(batch,k)[:,:128] for k in hist}))
        torch.testing.assert_close(regular,pos,atol=0,rtol=0)
        torch.testing.assert_close(regular,inv,atol=4e-4,rtol=0)
        assert not torch.equal(regular,part) and not torch.equal(regular,rev)
        report['arms'][f'graph{seed}_512']=dict(params=sum(p.numel() for p in model.parameters()),
            source_sha=ev.sha(path),optimizer_steps=state['steps'],external=batch.inputs.shape[-1],
            dense=model.dense_features(batch).shape[-1],candidate_order=changed(inv,regular),position=changed(pos,regular),
            history_reversed=changed(rev,regular),history_128=changed(part,regular))
    ev.write_report(HERE/'inputs.json',report)
    print(json.dumps(report),flush=True)


if __name__=='__main__': main()
