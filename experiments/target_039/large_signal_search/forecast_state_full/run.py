"""Train a set-conditioned tangent forecast and evaluate buyer-disjoint matched choices before export."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from .model import StateForecaster
from ..market.graph import RAW_TRAIN,RAW_VAL
from ..organic_choices.run import table_and_remap
from experiments.neural_fulltrain_20261117.compare import digest

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-forecast-state-full')
ARMS=('full','history','permuted')
SEED=84529


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-8)


def tangent(v,u):
    return v-(v*u).sum(-1,keepdims=True)*u


def clocks(ts):
    scale=2*np.pi/86400
    return np.column_stack((np.sin(ts*scale),np.cos(ts*scale),np.sin(ts*scale/7),np.cos(ts*scale/7))).astype('f4')


def regressors(u,t):
    return np.column_stack((u*11.313708,u*t[:,0,None]*8,u*t[:,1,None]*8,t,np.ones(len(t),'f4'))).astype('f4')


def common_motion(u,clk,truth,fit):
    dim=128*3+5;xx=np.zeros((dim,dim),'f8');xy=np.zeros((dim,128),'f8')
    for a in range(0,len(fit),8192):
        b=fit[a:a+8192];x=regressors(u[b],clk[b]);xx+=x.T@x;xy+=x.T@truth[b]
    penalty=np.eye(dim)*(.007*len(fit));penalty[-1,-1]=0
    return np.linalg.solve(xx+penalty,xy).astype('f4')


def common_predict(u,clk,coef):
    result=np.empty_like(u)
    for a in range(0,len(u),8192):
        s=slice(a,a+8192)
        result[s]=tangent(regressors(u[s],clk[s])@coef,u[s])
    return result


def matched_targets(d,u,truth,common,train):
    t=d['ts'];dt=d['next_ts'].astype('i8')-t;day=t.astype('i8')//86400
    horizon=np.digitize(dt,[3600,21600,86400])
    sel=u[train];mu=sel.mean(0);x=sel-mu
    _,basis=np.linalg.eigh(x.T@x);pr=(u-mu)@basis[:,-6:]
    cluster=((pr[:,:5]>np.median(pr[train,:5],axis=0))*np.array([1,2,4,8,16])).sum(1)
    dest=np.full(len(t),-1,'i4')
    # A partition followed by short cycles is a one-to-one target permutation. Pair close profiles before making cycles.
    for strata in (day*128+horizon*32+cluster,day*4+horizon,horizon):
        rem=train[dest[train]<0]
        if not len(rem):break
        ids=rem[np.lexsort((pr[rem,5],strata[rem]))]
        for g in np.split(ids,np.flatnonzero(np.diff(strata[ids]))+1):
            if len(g)<2:continue
            even=len(g) if len(g)%2==0 else len(g)-3
            if even:
                q=g[:even].reshape(-1,2);dest[q[:,0]]=q[:,1];dest[q[:,1]]=q[:,0]
            if even<len(g):dest[g[even:]]=np.roll(g[even:],1)
    keep=train[dest[train]>=0];j=dest[keep];assert len(np.unique(j))==len(keep) and np.all(d['uid'][keep]!=d['uid'][j])
    a=u[j];b=u[keep];cos=(a*b).sum(-1);res=truth[j]-common[j]
    # Exact parallel transport along the short geodesic of the unit sphere, with dot-product guard for antipodes.
    transported=res-(res*b).sum(-1,keepdims=True)/(1+cos[:,None]).clip(1e-5)*(a+b)
    fake=np.zeros_like(truth);fake[keep]=common[keep]+tangent(transported,b)
    info={'fit_rows':len(keep),'different_buyers':bool((d['uid'][j]!=d['uid'][keep]).all()),
          'same_day':float((day[j]==day[keep]).mean()),'same_horizon_bin':float((horizon[j]==horizon[keep]).mean()),
          'median_old_vector_cosine':float(np.median(cos)),'median_start_time_gap_hours':float(np.median(np.abs(t[j].astype('i8')-t[keep]))/3600)}
    return keep,fake,info


def packed(path,source,device):
    with np.load(path) as p:d={k:p[k] for k in p.files if k not in ('hist_item',)}
    table,(new_hist,new_items)=table_and_remap(source,d['hist_idx'],d['cand_idx'])
    d['hist_idx']=new_hist;d['cand_idx']=new_items
    u=unit(d['user'].astype('f4'));clk=clocks(d['ts'])
    d['size']=np.diff(d['offset'])
    bank={'table':table.to(device)}
    for k in ('hist_idx','hcat','htype','hsource','cand_idx','cat','raw','offset','hist_mask'):
        if k in d:bank[k]=torch.from_numpy(np.ascontiguousarray(d[k])).to(device)
    bank.update(u=torch.from_numpy(u).to(device),clk=torch.from_numpy(clk).to(device))
    return d,bank,u,clk


def groups(rows,size,rng,batch,training):
    bucket=np.digitize(size[rows],[8,16,24,32,48,64,96,128,160,192,256,320,400,512])
    batches=[]
    for k in np.unique(bucket):
        ids=rows[bucket==k]
        if training:ids=rng.permutation(ids)
        bs=min(batch,max(8,20000//max(1,int(size[ids].max()))))
        batches.extend(ids[a:a+bs] for a in range(0,len(ids),bs))
    if training:rng.shuffle(batches)
    return batches


def get(b,d,bank,device):
    ix=torch.as_tensor(b,device=device).long()
    hi=bank['hist_idx'][ix].long();h=F.normalize(bank['table'][hi].float(),dim=-1)
    hc,ht,hs=[bank[k][ix].long() for k in ('hcat','htype','hsource')]
    hm=bank['hist_mask'][ix].bool() if 'hist_mask' in bank else hc>=0
    n=d['size'][b];active_np=np.arange(n.max())<n[:,None]
    starts=bank['offset'][ix];col=torch.arange(int(n.max()),device=device)
    active=torch.as_tensor(active_np,device=device);ids=torch.where(active,starts[:,None]+col[None,:],0)
    ci=bank['cand_idx'][ids].long();cm=active&(ci>0)
    cv=F.normalize(bank['table'][ci].float(),dim=-1)
    ca=bank['cat'][ids].long().clamp(0,127);raw=bank['raw'][ids].float().nan_to_num(.5).clamp(0,1)
    return (bank['u'][ix],bank['clk'][ix],h,hc.clamp(0,127),hm,ht.clamp(0,127),hs.clamp(0,127),cv,ca,cm,raw),active_np


def objective(pred,truth,items,mask):
    err=pred.float()-truth
    mse=(err**2).sum(-1)
    proj=(items@err[:,:,None]).squeeze(-1)
    n=mask.sum(1).clamp_min(1)
    centered=proj-(proj*mask).sum(1,keepdim=True)/n[:,None]
    # This full-slate term distils differences of future-state projections, ignoring any shared catalogue offset.
    return (mse+48*(centered.square()*mask).sum(1)/n).mean()


def full_predictions(d,bank,u,common,models,rows,device,validation):
    out={k:np.zeros((len(rows),128),'f4') for k in (*ARMS,'recent','slate_mean')}
    ix=np.zeros(len(d['feed']),dtype='i4');ix[rows]=np.arange(len(rows))
    batches=groups(rows,d['size'],np.random.default_rng(SEED),128,False)
    with torch.inference_mode():
        for m in models.values():m.eval()
        for b in batches:
            ctx,_=get(b,d,bank,device)
            bi=torch.from_numpy(common[b]).to(device)
            u0,_,h,_,hm,_,_,c,_,cm,_=ctx
            known=hm[:,:8]&(h[:,:8].abs().sum(-1)>0)
            recent=(h[:,:8]*known[:,:,None]).sum(1)/known.sum(1,keepdim=True).clamp_min(1)
            slate=(c*cm[:,:,None]).sum(1)/cm.sum(1,keepdim=True).clamp_min(1)
            for k,v in (('recent',recent),('slate_mean',slate)):
                z=v-(v*u0).sum(-1,keepdim=True)*u0
                out[k][ix[b]]=z.cpu().numpy()
            for k,m in models.items():
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    p=m(*ctx,k=='history',bi)
                out[k][ix[b]]=p.float().cpu().numpy()
    out['common']=common[rows];out['old']=u[rows]
    for k,v in out.items():assert np.isfinite(v).all(),k
    return out


def source_checks(d,bank,rows,states,truth,oracleunit,device):
    measured={};changed=np.linalg.norm(truth[rows],axis=1)>1e-6
    duration=d['next_ts'][rows].astype('i8')-d['ts'][rows]
    measured['movement']={k:float((unit(v[changed])*oracleunit[rows][changed]).sum(-1).mean()) for k,v in states.items() if k!='old'}
    checks={}
    for method in ('pair_neg','pair_hard'):
        pidx=d['pair_pos'][rows].astype('i8');nidx=d[method][rows].astype('i8')
        good=(pidx>=0)&(nidx>=0)&changed
        delta=np.zeros((len(rows),128),'f4')
        use=np.flatnonzero(good)
        for a in range(0,len(use),8192):
            j=use[a:a+8192]
            ix=torch.as_tensor(np.stack((pidx[j],nidx[j]),1),device=device)
            v=F.normalize(bank['table'][bank['cand_idx'][ix].long()].float(),dim=-1)
            delta[j]=(v[:,0]-v[:,1]).cpu().numpy()
        margin=(oracleunit[rows]*delta).sum(1)
        vals={k:(v*delta).sum(1) for k,v in {**states,'full_minus_history':states['full']-states['history'],
                 'permuted_minus_history':states['permuted']-states['history'],'oracle':oracleunit[rows]}.items()}
        for tag,select in (('all',good),('1h',good&(duration<=3600)),('24h',good&(duration<=86400)),('over24h',good&(duration>86400))):
            x={}
            for k,s in vals.items():
                z=s[select];a=margin[select]
                if not len(z):continue
                cc=float(np.corrcoef(z,a)[0,1]) if len(z)>2 and np.std(z)>0 and np.std(a)>0 else None
                x[k]={'pair_accuracy':float(((z>0)+.5*(z==0)).mean()),'oracle_margin_corr':cc,
                      'oracle_agreement':float(((z*a>0)+.5*(z*a==0)).mean())}
            checks[method+'_'+tag]={'rows':int(select.sum()),'models':x}
    measured.update(matched_choices=checks,held_rows=len(rows),changed=int(changed.sum()))
    return measured


def export(d,bank,rows,states,valid,device):
    n=d['size'];owner=np.repeat(np.arange(len(n),dtype='i4'),n)
    write={}
    for k in (*ARMS,'recent','common','old'):
        v=states[k]
        pred=np.empty(len(owner),'f4')
        for a in range(0,len(owner),32768):
            sl=slice(a,a+32768)
            vv=F.normalize(bank['table'][bank['cand_idx'][sl].long()].float(),dim=-1)
            s=(torch.as_tensor(v[owner[sl]],device=device)*vv).sum(1).cpu().numpy();pred[sl]=s
        pred[~valid[owner]]=0.;write[k]=pred
    frame=pl.DataFrame({'feed_id':np.repeat(d['feed'],n),'item_id':d['item'],**write})
    frame.sort('feed_id','item_id').write_parquet(WORK/'validation.parquet')


def main(device,batch):
    torch.set_num_threads(3);torch.set_float32_matmul_precision('high')
    d,bank,u,clk=packed(WORK/'train.npz',RAW_TRAIN,device)
    nxt=unit(d['next_user'].astype('f4'))
    valid=(np.linalg.norm(u,axis=1)>.9)&(np.linalg.norm(nxt,axis=1)>.9)
    fit=np.flatnonzero(valid&~d['held'].astype(bool));held=np.flatnonzero(valid&d['held'].astype(bool))
    assert not np.intersect1d(d['uid'][fit],d['uid'][held]).size and d['next_ts'][fit].max()<d['ts'][held].min()
    assert (d['ts']<d['next_ts']).all()
    actual=tangent(nxt,u);norm=np.linalg.norm(actual,axis=1);oracle=actual/norm[:,None].clip(1e-7)
    truth=oracle*np.minimum(1.,norm/.12)[:,None]
    truth[norm<1e-5]=0;oracle[norm<1e-5]=0
    coef=common_motion(u,clk,truth,fit);common=common_predict(u,clk,coef)
    fit,fake,donor=matched_targets(d,u,truth,common,fit)
    np.save(WORK/'common-coef.npy',coef)
    rng=np.random.default_rng(SEED);models={};opt={};sch={}
    for k in ARMS:
        torch.manual_seed(SEED);models[k]=StateForecaster().to(device)
        opt[k]=torch.optim.AdamW(models[k].parameters(),lr=.001,weight_decay=.008)
    planned=groups(fit,d['size'],rng,batch,False)
    for k in ARMS:sch[k]=torch.optim.lr_scheduler.CosineAnnealingLR(opt[k],T_max=len(planned)*3,eta_min=.0001)
    epochs=[];devcommon=torch.from_numpy(common).to(device);tar=torch.from_numpy(truth).to(device);shuf=torch.from_numpy(fake).to(device)
    for epoch in range(3):
        for m in models.values():m.train()
        tick=time.monotonic();losses={k:0. for k in ARMS}
        for ii,b in enumerate(groups(fit,d['size'],rng,batch,True)):
            ctx,_=get(b,d,bank,device);ix=torch.as_tensor(b,device=device)
            c,cm=ctx[7],ctx[9];cpu=torch.random.get_rng_state();gpu=torch.cuda.get_rng_state() if device.type=='cuda' else None
            for k,m in models.items():
                torch.random.set_rng_state(cpu)
                if gpu is not None:torch.cuda.set_rng_state(gpu)
                with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                    z=m(*ctx,k=='history',devcommon[ix])
                y=(shuf if k=='permuted' else tar)[ix]
                loss=objective(z.float(),y,c,cm);opt[k].zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt[k].step();sch[k].step();losses[k]+=float(loss.detach())*len(b)
            if (ii+1)%400==0:print('epoch',epoch+1,'batches',ii+1,'/',len(planned),flush=True)
        measurement={'epoch':epoch+1,'seconds':time.monotonic()-tick,'loss':{k:v/len(fit) for k,v in losses.items()}}
        epochs.append(measurement);print(measurement,flush=True)
    for k,m in models.items():torch.save(m.state_dict(),WORK/f'forecast-{k}.pt')
    own=full_predictions(d,bank,u,common,models,held,device,False)
    diagnostics=source_checks(d,bank,held,own,truth,oracle,device)
    record={'source_hash':digest(WORK/'train.npz'),'seed':SEED,'device':str(device),'epochs':epochs,'fit_rows':len(fit),
            'fit_changed':int((norm[fit]>.00001).sum()),'held':diagnostics,'donor':donor,
            'shared_model_params':sum(p.numel() for p in models['full'].parameters()),'batch':batch}
    (HERE/'training.json').write_text(json.dumps(record,indent=2)+'\n')
    print('HELD',diagnostics['movement'],diagnostics['matched_choices']['pair_hard_all'],flush=True)
    del d,bank,tar,shuf,devcommon
    if device.type=='cuda':torch.cuda.empty_cache()
    d,bank,u,clk=packed(WORK/'val.npz',RAW_VAL,device)
    cc=common_predict(u,clk,coef);rows=np.arange(len(d['feed']));states=full_predictions(d,bank,u,cc,models,rows,device,True)
    export(d,bank,rows,states,np.linalg.norm(u,axis=1)>.9,device)
    print('Export finished',len(d['cand_idx']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',required=True);p.add_argument('--batch',type=int,default=160)
    a=p.parse_args();main(torch.device(a.device),a.batch)
