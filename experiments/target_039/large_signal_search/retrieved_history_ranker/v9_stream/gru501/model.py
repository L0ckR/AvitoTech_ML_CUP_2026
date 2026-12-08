"""Original 501 GRU preset and its native six-field trajectory input contract."""
from datetime import datetime
import numpy as np
import torch
from ...performance_audit.v9_cpu import sources
from ...muon import muon_class

FIRST_SCORED_TRAIN=int(datetime.fromisoformat('2026-09-09T00:00:00+03:00').timestamp())
EXTRA_NAMES=('pre2_fe_z','pre2_new_z','pre2_fe_s','pre2_new_s','pre2_hmax32','has:pre2_fe')


def ranker(trajectory=True):
    lib, _, _, names=sources()
    fields=list(names.POPULARITY_INPUTS+names.FEED_CONTEXT_INPUTS)
    relative=['seq_cv_invd20','it_hist_all_luo']
    only=[]
    if trajectory:
        fields.extend(EXTRA_NAMES)
        only=['pre2_fe_s','pre2_new_s','pre2_hmax32']
        relative+=only
    rel=[fields.index(n) for n in relative]
    relonly=[fields.index(n) for n in only] or None
    return lib.Ranker(d=128,heads=4,hist_layers=1,blocks=2,drop=.1,
                      use_hist=True,use_set=True,use_pos_tower=False,aux_pos=True,ff=2,
                      sim_bias=1,pos_mode='both',n_dense=lib.N_DENSE+2+len(fields)+2*len(rel)-len(only),
                      domain=True,xt_names=fields,arch='gru',xt_rel=rel,
                      xt_idcols=list(range(8)),xt_relonly=relonly,attn_gate=True,split_kv=True,retr_m=16)


def batch_with_trajectory(batch, raw, supplied=None):
    """Attach six post-loader columns aligned by native row, or exact early-window missing values."""
    if batch['xt'].shape[-1]!=28:
        raise ValueError('Expected eight population and twenty context columns')
    if supplied is None:
        which=batch['fidx'].detach().cpu().numpy()
        if raw.split!='train' or np.any(np.asarray(raw.timestamp)[which]>=FIRST_SCORED_TRAIN):
            raise ValueError('This date/split needs the staged trajectory inputs')
        values=batch['xt'].new_zeros((*batch['xt'].shape[:2],6))
    else:
        if supplied.shape!=(len(raw.iid),6) or supplied.dtype!=torch.float16 or supplied.device!=batch['xt'].device:
            raise ValueError('Expected six post-loader float16 trajectory fields in shard candidate order')
        values=supplied[batch['ci']]
        if not torch.isfinite(values).all() or ((values[...,-1]!=0)&(values[...,-1]!=1)).any():
            raise ValueError('Bad trajectory values or presence flag')
    return dict(batch,xt=torch.cat([batch['xt'],values],dim=-1))


def optimizers(model,lr):
    # lab/nn/train.py uses the parameter name as well as its rank for weight decay.
    named=list(model.named_parameters())
    hidden={f'{k}.weight' for k,m in model.named_modules() if isinstance(m,torch.nn.Linear) and min(m.weight.shape)>1}
    decay=[]; no_decay=[]
    for k,par in named:
        if k not in hidden:
            (decay if par.ndim>=2 and 'emb' not in k else no_decay).append(par)
    adam=torch.optim.AdamW([{'params':decay,'weight_decay':.02},{'params':no_decay,'weight_decay':0.}],lr=lr,betas=(.9,.98))
    muon=muon_class()([p for k,p in named if k in hidden],lr=lr,weight_decay=.02,momentum=.95,
                      nesterov=True,adjust_lr_fn='match_rms_adamw')
    return adam,muon
