"""Refit a history-intent model on earlier random slates, starting exactly at a frozen three-model anchor."""
import json
from types import SimpleNamespace
import numpy as np
import polars as pl
import torch

from ..fdx_pilot import blend, verify
from . import scores
from .intent import Slates,Intent,OUT,PARENT,predict,zscore


def source_norm():
    x=np.load(PARENT/'train/x.npy',mmap_mode='r')
    i=np.random.default_rng(433).choice(len(x),min(140000,len(x)),replace=False)
    v=x[i].astype('f')
    return v.mean(0,dtype='d').astype('f'),np.maximum(v.std(0,dtype='d').astype('f'),.02)


def anchor(split,table,r):
    models=blend.CACHE/'fdx-pilot-all'
    return sum(w*zscore(np.load(models/f'{model}-{split}.npy'),table,r)
               for model,w in [('fdx',.7),('teacher',.15),('baseline',.15)])


def starting(data, obj):
    model=Intent(data.x.shape[1],data.ed.shape[-1],data.gt.shape[-1])
    model.load_state_dict(torch.load(OUT/f'{obj}-5.pt',map_location='cpu',weights_only=True))
    return model


def fine(data, use, obj, shifted, epochs):
    net=starting(data,obj)
    opt=torch.optim.AdamW(net.parameters(),lr=.00022,weight_decay=.015)
    rng=np.random.default_rng(21493)
    for k in range(epochs):
        net.train()
        for ids in data.plan(use,rng):
            x,e,g,act,mask,_,y,ix=data.batch(ids)
            m,c,w=net(x,e,g,act,mask,torch.zeros_like(mask,dtype=x.dtype))
            j=c+w[:,None,:]+torch.from_numpy(shifted[ix])[:,:,None]
            a=j.logsumexp(1)
            yy=y*mask; n=yy.sum(1)
            if obj=='joint':
                logp=torch.logsumexp((yy.unsqueeze(-1)*(j-a[:,None,:])).sum(1)+a.log_softmax(1),dim=1)
            else:
                logp=(yy*(j.logsumexp(2)-a.logsumexp(1,keepdim=True))).sum(1)
            loss=(-logp[n>0]/n[n>0]).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite adaptation loss')
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3);opt.step()
    return net


def main():
    norm=source_norm();val=Slates('val',norm)
    tab,rf,keys=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),tab,rf,keys)
    masks=blend.wave_masks(tab);e=masks['early']; yy=labels['target'].to_numpy()
    base=anchor('val',tab,rf)
    test_user=pl.read_parquet(blend.FLAT/'test/feeds.parquet',columns=['user_id'])['user_id'].to_numpy()
    user=tab['user_id'].to_numpy()
    fit=masks['calibration']&~np.isin(user,test_user[test_user>0])
    grid={}; nets={}; shifts={}
    for obj in ['joint','marginal']:
        init=predict(starting(val,obj),val);shift=base-init;shifts[obj]=shift
        for ep in [1,4]:
            model=fine(val,np.flatnonzero(fit),obj,shift,ep)
            p=shift+predict(model,val)
            nets[obj,ep]=model
            for scale in [0,.5,1.0,2]:
                v=base+scale*(p-base)
                grid[obj,ep,scale]=float(scores.pack(v,yy,tab,e).mean())
            print(obj,ep,'early',grid[obj,ep,1.],flush=True)
    obj,ep,w=max(grid,key=grid.get)
    model=nets[obj,ep]; shift=shifts[obj]
    out=base+w*(shift+predict(model,val)-base)
    known=np.where(user>0,user,-1-tab['feed_id'].to_numpy().astype('i8'))
    fold=pl.Series(known).hash(923).to_numpy()%4
    for i in range(4):
        train=fit & (fold!=i); hold=fit & (fold==i)
        warm=fine(val,np.flatnonzero(train),obj,shift,ep)
        h=hold[rf]
        out[h]=base[h]+w*(shift+predict(warm,val)-base)[h]
    waves,sig=scores.official_report(labels,out,tab,rf,masks)
    raw,_=scores.official_report(labels,base,tab,rf,masks)
    np.save(OUT/'adapted-val.npy',out)
    del val.x,val.ed
    tst=Slates('test',norm);tab,rf,keys=blend.load_split(blend.FLAT,'test',scores.ALIGN['test'])
    base=anchor('test',tab,rf);shift=base-predict(starting(tst,obj),tst)
    p=base+w*(shift+predict(model,tst)-base)
    np.save(OUT/'adapted-test.npy',p)
    receipt=blend.serialize_submission(OUT/'adapted-submission.parquet',p,keys,blend.TEMPLATE)
    torch.save(model.state_dict(),OUT/'adapted.pt')
    result=dict(selected=dict(objective=obj,epochs=ep,scale=w),early_grid={str(k):v for k,v in grid.items()},
                fit_earlier_val=int(fit.sum()),folds=4,base=raw,waves=waves,scorer=sig,test=receipt)
    (OUT/'adapted.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['selected'],waves,flush=True)

if __name__=='__main__':main()
