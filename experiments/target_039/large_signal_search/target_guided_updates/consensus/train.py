"""Source-only updates supported by NDCG-weighted preferences on two disjoint target groups."""
import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

from ...prefix_item_choice.data import SUP
from ..train import (PRETRAIN, Scorer, protected_target, source_data, clean_rows, score,
                     dot_losses, normalize, device, weights_for, permuted)

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-target-guided-consensus')
ARMS=('real','shuffled','uniform','direct')


def lambda_loss(net,rr,valid,target,frozen):
    s=target['base'][rr]+net(target['x'][rr])-frozen[rr]
    y=(target['y'][rr]>0)&valid
    p,j=y.nonzero(as_tuple=True)
    neg=valid[p]&~y[p]
    v=s.masked_fill(~valid,-1e6)
    tie_order=y.long().argsort(dim=1,stable=True)
    sort_by_score=v.detach().gather(1,tie_order).argsort(descending=True,dim=1,stable=True)
    rank=tie_order.gather(1,sort_by_score).argsort(dim=1)
    disc=(rank.float()+2).log2().reciprocal()
    slots=torch.arange(s.shape[1],device=s.device)
    ideal=((slots.float()+2).log2().reciprocal()*(slots<y.sum(1,keepdim=True))).sum(1)
    mass=(disc[p]-disc[p,j,None]).abs()*neg / (ideal[p,None]*neg.sum(1,keepdim=True).clamp_min(1))
    return (mass*F.softplus(s[p]-s[p,j,None])).sum()/len(rr)


def directions(net,target,frozen,parts,params):
    vectors=[];values=[]
    for ids in parts:
        grads=[torch.zeros_like(p) for p in params.values()];risk=0.
        for batch in np.array_split(ids,(len(ids)+63)//64):
            ix,mask=clean_rows(batch,target)
            loss=lambda_loss(net,ix,mask,target,frozen)
            w=len(batch)/len(ids); risk+=loss.detach().item()*w
            v=torch.autograd.grad(loss,tuple(params.values()))
            for total,part in zip(grads,v):total.add_(part,alpha=w)
        vectors.append(grads);values.append(risk)
    return vectors,values


def cosine(grads):
    a,b=[torch.cat([p.flatten() for p in side]) for side in grads]
    return float(F.cosine_similarity(a,b,dim=0))


def run(seed,target,source):
    torch.manual_seed(seed)
    state=torch.load(PRETRAIN/f'ordinary-{seed}.pt',weights_only=True,map_location='cuda')
    net=Scorer(state['mean'],state['deviation']).cuda();net.load_state_dict(state);net.position.requires_grad_(False)
    params={k:p for k,p in net.named_parameters() if p.requires_grad};frozen=score(net,target['x'])
    use=target['use']; uid=target['uid'][use]
    keys=np.where(uid>0,uid,np.load(SUP/'val/feed.npy')[use])
    halves=(keys.astype('uint64')*11400714819323198485)>>63
    parts=[use[halves==i] for i in (0,1)]
    known=[target['uid'][part] for part in parts];assert not np.intersect1d(known[0][known[0]>0],known[1][known[1]>0]).size
    rng=np.random.default_rng(seed+72033)
    for _ in range(3):rng.permutation(use)  # identical source order as initial per-batch experiment
    cases=np.array_split(rng.permutation(source['use']),237)
    power=[]; report={}
    for arm in ARMS:
        net.load_state_dict(state)
        opt=torch.optim.AdamW(params.values(),lr=.00013,weight_decay=.001,fused=True)
        shuffle_rng=np.random.default_rng(4909+seed);diagnostics=[];ess=[]
        for n,prod in enumerate(cases):
            opt.zero_grad(set_to_none=True)
            if n%40==0 and arm in ('real','direct'):
                grads,risks=directions(net,target,frozen,parts,params)
                check=dict(step=n,risks=risks,cosine=cosine(grads));diagnostics.append(check)
            if arm=='direct':
                for p,a,b in zip(params.values(),*grads):p.grad=(a+b)*.5
            else:
                q=device(prod);ix=source['ix'][q].long();x=source['x'][ix.clamp_min(0)]
                w=weights_for(source['neg'][q],ix[:,1:]>=0,'importance')
                logits=net(x)+net.position(source['pc'][ix.clamp_min(0)].long()).squeeze(-1)
                margin=logits[:,1:]-logits[:,:1]
                loss=(F.softplus(margin)*w).sum(1)
                if arm=='real':
                    a,b=[dot_losses(net,params,g,x,margin,w) for g in grads]
                    coef=normalize(torch.sqrt(a.clamp_min(0)*b.clamp_min(0)))
                    power.append(coef.cpu().numpy());ess.append(float(coef.square().mean().reciprocal()))
                    if n%40==0:
                        check.update(source_rho=float(spearmanr(a.cpu().numpy(),b.cpu().numpy()).statistic),
                                     agree_positive=float(((a>0)&(b>0)).float().mean()))
                elif arm=='shuffled':coef=device(permuted(power[n],source['strata'][prod],shuffle_rng))
                else:coef=torch.ones_like(loss)
                (loss*coef).mean().backward()
            torch.nn.utils.clip_grad_norm_(params.values(),2.)
            opt.param_groups[0]['lr']=.00013*(.2+.8*(1+np.cos(np.pi*n/len(cases)))/2)
            opt.step()
        delta=(score(net,target['x'])-frozen).cpu().numpy();assert np.isfinite(delta).all()
        np.save(WORK/f'{arm}-{seed}-val.npy',delta);torch.save(net.state_dict(),WORK/f'{arm}-{seed}.pt')
        report[arm]=dict(steps=len(cases),source=0 if arm=='direct' else len(source['use']),target_sizes=[len(a) for a in parts],
                         source_order_sha256=hashlib.sha256(np.concatenate(cases).tobytes()).hexdigest(),
                         calibration_folds=target['folds'],mean_effective_fraction=float(np.mean(ess)) if ess else None,refresh=diagnostics)
        (HERE/f'training-{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
        print(seed,arm,round(float(delta.std()),5),flush=True)


def main(seeds):
    torch.set_num_threads(2);WORK.mkdir(exist_ok=True)
    target=protected_target(separate_calibration=True);source=source_data(target)
    for k in seeds:run(k,target,source)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('seeds',type=int,nargs='+');main(parser.parse_args().seeds)
