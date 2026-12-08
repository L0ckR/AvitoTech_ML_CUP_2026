"""Warm r02 consistency under coherent candidate affine feature shifts."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.observation_model.neural_cache import load_data
from experiments.target_039.terminal_mask.measure import FEATURES, VAL, evaluate, score
from neural_data import collate_feeds
from neural_model import HistoryRanker, ranking_loss
from neural_train import FIT_END, TUNE_END

ANCHOR = Path('/tmp/avito-fulltrain/results/train-r02/seed-666/model.pt')
FEATURES_AUGMENT = ('f4','f5')
SEED = 666
WIDTH = 64
HISTORY = 128
MODES = ('random', 'adversarial')


class Transform:
    def __init__(self, data, use, normalization):
        self.abs = [data.feature_names.index(key) for key in FEATURES_AUGMENT]
        self.diff = [data.feature_names.index(f'{key}_feed_diff') for key in FEATURES_AUGMENT]
        self.ranks = [data.feature_names.index(f'{key}_feed_rank') for key in FEATURES_AUGMENT]
        self.column_ids = [*self.abs,*self.diff,*self.ranks]
        self.center = torch.tensor(normalization['mean'],dtype=torch.float32)
        self.scales = torch.tensor(normalization['scale'],dtype=torch.float32)
        raw = data.features.numpy()
        mean, spread = [], []
        for idx in use:
            lo,hi=data.offsets[idx:idx+2]
            a,d,r = [raw[lo:hi,col] for col in (self.abs,self.diff,self.ranks)]
            n = r > 0
            count = n.sum(0).clip(1)
            mean.append((a*n).sum(0)/count/self.scales[self.abs].numpy())
            spread.append(np.sqrt((d*d*n).sum(0)/count)/self.scales[self.abs].numpy())
        mean, spread = np.asarray(mean), np.asarray(spread)
        limits = []
        for k in range(2):
            a = .25*np.diff(np.quantile(mean[:,k],[.25,.75]))[0]
            d = .25*np.diff(np.quantile(np.log(spread[spread[:,k]>1e-6,k]),[.25,.75]))[0]
            limits.append((min(.75,a),min(.25,d)))
        self.limits = torch.from_numpy(np.asarray(limits,dtype=np.float32))
        if not (self.limits>0).all():
            raise ValueError('Feature-shift bounds must be positive')

    def raw(self,data,chosen):
        return pad_sequence([data.features[data.offsets[i]:data.offsets[i+1],self.column_ids] for i in chosen],batch_first=True)

    def apply(self, batch, raw, theta):
        a,d,r=raw.split(2,dim=-1)
        preserve=(~batch['candidate_padding'])[...,None] & (r>0)
        delta=theta[:,None,:,:]*self.limits[None,None,:,:]
        location,wide=delta.unbind(-1)
        shift_abs = location + wide*d/self.scales[self.abs]
        shift_diff = wide*d/self.scales[self.diff]
        x=batch['candidate_features']
        transformed=x.clone()
        normalized_a=(a-self.center[self.abs])/self.scales[self.abs]
        normalized_d=(d-self.center[self.diff])/self.scales[self.diff]
        transformed[...,self.abs] = torch.where(preserve,(normalized_a+shift_abs).clamp(-10,10),x[...,self.abs])
        transformed[...,self.diff] = torch.where(preserve,(normalized_d+shift_diff).clamp(-10,10),x[...,self.diff])
        return {**batch,'candidate_features':transformed}


def make_model(checkpoint):
    m=HistoryRanker(**checkpoint['model_params'])
    m.load_state_dict(checkpoint['state_dict'],strict=True)
    return m


def visit_plan(data,subset,seed):
    rng=np.random.default_rng(seed)
    order=rng.permutation(subset)
    slate=np.diff(data.offsets)[order]
    hist=np.diff(data.history_offsets)[order]
    order=order[np.lexsort((slate//16,hist//32))]
    batches=np.array_split(order,np.arange(WIDTH,len(order),WIDTH))
    plan=[batches[i] for i in rng.permutation(len(batches))]
    np.testing.assert_array_equal(np.sort(np.concatenate(plan)),np.sort(subset))
    return plan


def get_batch(data,pick):
    return collate_feeds([data[int(i)] for i in pick])


def padded_scores(data,clean,indices):
    return pad_sequence([torch.from_numpy(clean[data.offsets[i]:data.offsets[i+1]]) for i in indices],batch_first=True)


def rows_for(data,indices):
    return np.concatenate([np.arange(data.offsets[i],data.offsets[i+1]) for i in indices])


def masked_log_probability(logits,padding):
    return F.log_softmax(logits.masked_fill(padding,-1e9),dim=-1)


def consistency(student,teacher,padding):
    l1,l0=[masked_log_probability(z,padding) for z in (student,teacher)]
    return (l0.exp()*(l0-l1)).masked_fill(padding,0).sum(-1)


def teacher_preflight(teacher,data,chosen,transform,random_signs):
    clean=np.zeros(len(data.keys),dtype=np.float32)
    directions=np.zeros((len(data),2,2),dtype=np.float32)
    gradients=[]
    actual=[]
    for iteration,indices in enumerate(visit_plan(data,chosen,SEED+4)):
        batch=get_batch(data,indices)
        raw=transform.raw(data,indices)
        theta=torch.zeros((len(indices),2,2),requires_grad=True)
        unchanged=transform.apply(batch,raw,theta)
        torch.testing.assert_close(unchanged['candidate_features'],batch['candidate_features'],rtol=0,atol=0)
        pad=batch['candidate_padding']
        values=teacher(unchanged)
        objective=ranking_loss(values,batch['target'],pad,'listnet')
        gradient,=torch.autograd.grad(objective,theta)
        sign=torch.where(gradient>=0,1.,-1.)
        if not torch.isfinite(gradient).all():
            raise ValueError('Invalid direction gradient')
        positions=rows_for(data,indices)
        clean[positions]=values.detach()[~pad].numpy()
        directions[indices]=sign.numpy()
        rs=torch.from_numpy(random_signs[indices])
        gradients.append(torch.stack([(gradient*sign).sum(),(gradient*rs).sum()]).numpy())
        if iteration < 4:
            with torch.no_grad():
                obj=[]
                for variation in (rs,sign):
                    perturbed=transform.apply(batch,raw,variation)
                    out=teacher(perturbed)
                    obj.append({'loss_change':float(ranking_loss(out,batch['target'],pad,'listnet')-objective),
                                'teacher_kl':float(consistency(out,values.detach(),pad).mean())})
                actual.append({'feeds':len(indices),'random':obj[0],'adversarial':obj[1]})
        if (iteration+1)%20==0:
            print(json.dumps({'teacher_batches':iteration+1}),flush=True)
    if not (np.abs(directions[chosen])==1).all() or not (np.abs(random_signs[chosen])==1).all():
        raise ValueError('Control and treatment must have identical per-feature magnitudes')
    gain=np.stack(gradients).mean(0)
    return clean,directions,{'first_order_ListNet_change':dict(zip(('adversarial','random'),gain.tolist(),strict=True)),
                             'finite_shift_check_first_four_batches': actual}


def fit(model,data,plan,teacher,signs,shifted,transform,mode):
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-5,weight_decay=.01)
    losses,total=[],[]
    model.train()
    for step,ids in enumerate(plan):
        batch=get_batch(data,ids)
        changed=shifted[ids]
        use=torch.from_numpy(changed)
        raw=transform.raw(data,ids)
        theta=torch.from_numpy(signs[ids])
        if use.any():
            source_scores=padded_scores(data,teacher,ids)
            batch=transform.apply(batch,raw,theta)
        torch.manual_seed(SEED+1000+step)
        logits=model(batch)
        pad=batch['candidate_padding']
        supervised=ranking_loss(logits,batch['target'],pad,'listnet')
        kl=consistency(logits[use],source_scores[use],pad[use]).mean() if use.any() else logits.new_zeros(())
        loss=supervised + .5*kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        optimizer.step()
        losses.append([float(supervised.detach()),float(kl.detach())])
        total.append(len(ids))
        if (step+1)%30==0 or step+1==len(plan):
            print(json.dumps({'arm':mode,'step':step+1,'steps':len(plan),'batch_loss':float(loss.detach())}),flush=True)
    return {'steps':len(plan),'feeds':sum(total),'shifted':int(sum(shifted[i].sum() for i in plan)),
            'mean_train_listnet_and_kl':np.average(losses,axis=0,weights=total).tolist()}


@torch.no_grad()
def stress(model,data,indices,transform):
    model.eval()
    values=[]
    for ids in visit_plan(data,indices,SEED+5):
        batch=get_batch(data,ids)
        raw=transform.raw(data,ids)
        anchor=model(batch)
        sd=[]
        for sign in (1.,-1.):
            theta=torch.full((len(ids),2,2),sign)
            shifted=model(transform.apply(batch,raw,theta))
            sd.append(consistency(shifted,anchor,batch['candidate_padding']).numpy())
        values.extend(np.mean(sd,axis=0).tolist())
    return {'feeds':len(values),'shift_mean_kl':float(np.mean(values)),'shift_p90_kl':float(np.quantile(values,.9))}


def train_state_hash(model):
    h=hashlib.sha256()
    for t in model.state_dict().values():
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main(out):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    started=time.monotonic()
    cp=torch.load(ANCHOR,map_location='cpu',weights_only=True)
    if(cp['epoch'],cp['model_params']['history_limit'])!=(5,256):
        raise ValueError('Wrong archived checkpoint')
    cp['model_params']['history_limit']=HISTORY
    cp['state_dict']['position.weight']=cp['state_dict']['position.weight'][:HISTORY]
    d=load_data(VAL,FEATURES,cp)
    time_rows=d.feeds['timestamp'].to_numpy()
    earlier=np.flatnonzero(time_rows<=FIT_END)
    held=np.flatnonzero(time_rows>FIT_END)
    users=d.feeds['user_id'].to_numpy()
    r=earlier[(users[earlier]<=0)|~np.isin(users[earlier],users[held])]
    before,after=held[time_rows[held]<=TUNE_END],held[time_rows[held]>TUNE_END]
    if (len(earlier),len(r),len(before),len(after))!=(7543,7533,2069,4811):
        raise ValueError('Unexpected data split')
    manifest=Transform(d,r,cp['normalization'])
    rng=np.random.default_rng(SEED+2)
    picked=np.sort(rng.choice(r,len(r)//2,replace=False))
    shifted=np.zeros(len(d),dtype=bool)
    shifted[picked]=True
    random=np.zeros((len(d),2,2),dtype=np.float32)
    random[picked]=rng.choice([-1.,1.],size=(len(picked),2,2))
    stress_set=[np.sort(rng.choice(pool,256,replace=False)) for pool in (before,after)]
    plan=visit_plan(d,r,SEED+3)
    teacher=make_model(cp).eval().requires_grad_(False)
    origin=train_state_hash(teacher)
    print(json.dumps({'pinned_anchor':digest(ANCHOR),'train_feeds':len(r),'shifted':len(picked),
                      'f4_f5_loc_spread_bounds':manifest.limits.tolist(),'steps':len(plan)}),flush=True)
    clean,adv,attack=teacher_preflight(teacher,d,picked,manifest,random)
    print(json.dumps({'teacher_first_order':attack}),flush=True)
    models={'warm_initial': {name:stress(teacher,d,ids,manifest) for name,ids in zip(('early','late'),stress_set,strict=True)}}
    by_mode={}
    for mode,signs in zip(MODES,(random,adv),strict=True):
        m=make_model(cp)
        if train_state_hash(m)!=origin:
            raise ValueError('Warm arm changed initial state')
        stat=fit(m,d,plan,clean,signs,shifted,manifest,mode)
        by_mode[mode]=score(m,d,held,WIDTH)
        stat['final_sha256']=train_state_hash(m)
        if stat['final_sha256']==origin or torch.equal(m.encoder.layers[0].self_attn.in_proj_weight,cp['state_dict']['encoder.layers.0.self_attn.in_proj_weight']):
            raise ValueError('Expected an actual update of the r02 encoder')
        stat['stress']={name:stress(m,d,ids,manifest) for name,ids in zip(('early','late'),stress_set,strict=True)}
        models[mode]=stat
    pairs=(('adversarial','random'),('adversarial','r02'),('random','r02'),('preserve_sid_adversarial','preserve_sid_random'),
           ('preserve_sid_adversarial','sid'),('preserve_sid_random','sid'))
    report={'checkpoint_sha256':digest(ANCHOR),'initial_weights_sha256':origin,'history_limit':HISTORY,
            'features':FEATURES_AUGMENT,'loc_spread_bounds':manifest.limits.tolist(),'attack_witness':attack,
            'fit_and_stress':models,'evaluation':evaluate(d,by_mode,pairs),'elapsed_seconds':time.monotonic()-started}
    out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args().output)
