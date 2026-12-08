"""Learn an external-rank residual from unlabelled test slates, then evaluate its transfer to official val."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import polars as pl
from scipy.special import ndtri
import torch
from torch import nn

from .. import validation
from ..fdx_pilot import blend, verify
from . import stack, scores

BATCH=2048


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def quant(x):
    return np.rint(np.clip(unit(x)*127,-127,127)).astype('i1')


def prepare(split):
    table,rowfeed,keys,x,names,_=stack.features(split)
    d=blend.FLAT/split
    entries=blend.TEMPLATE.parent/split/'item_embeddings'
    meta=json.loads((entries/'data.meta').read_text())
    emb=np.memmap(entries/'data.memmap',dtype='i1',mode='r',shape=tuple(meta['shape']))
    cid=np.load(d/'cand_emb_idx.npy'); hid=np.load(d/'hist_emb_idx.npy')
    qviews=np.zeros((len(table),4,128),dtype='i1')
    qviews[:,0]=quant(np.load(d/'user_emb.npy').astype('f'))
    cv=np.zeros((len(rowfeed),128),dtype='i1'); near=np.zeros_like(cv)
    for i,(cs,m,hs,h) in enumerate(table.select('cand_off','M','hist_off','H').iter_rows()):
        sl=slice(cs,cs+m)
        cids=cid[sl]
        cand=unit(emb[np.maximum(cids,0)].astype('f'))
        cand[cids<0]=0
        cv[sl]=quant(cand)
        qviews[i,1]=quant(cand.mean(0))
        hids=hid[hs:hs+h]
        good=hids>=0
        if not good.any(): continue
        hist=unit(emb[hids[good]].astype('f'))
        qviews[i,2]=quant(hist.mean(0))
        # Upweight most recent events, following the first-N loader convention.
        qviews[i,3]=quant(np.average(hist,axis=0,weights=1/np.sqrt(1+np.flatnonzero(good))))
        affin=cand@hist.T
        att=np.exp(12*(affin-affin.max(1,keepdims=True)))
        near[sl]=quant(att@hist)
    # Midranks of the strongest genuine FDX logits are the point of reference for both heads.
    pct=(blend.midrank(x[:,names.index('z_fdx')],rowfeed)-.5)/table['M'].to_numpy()[rowfeed]
    base=ndtri(pct).astype('f')
    print('prepared',split,x.shape,flush=True)
    return dict(tab=table,rowfeed=rowfeed,keys=keys,x=x,cv=cv,near=near,view=qviews,base=base,names=names)


def donor_scores(test):
    frame=pl.DataFrame(test['keys'],schema=validation.KEYS,orient='row')
    rec=json.loads((Path(__file__).parents[1]/'fdx_transfer/external-20pct/comparison.json').read_text())
    matrices=[]
    sz=test['tab']['M'].to_numpy()[test['rowfeed']]
    for name in ['E155','E125b']:
        info=rec['parents'][name]; p=Path(info['file'])
        assert blend.sha256(p)==info['sha256']
        df=pl.read_parquet(p)
        arr=frame.join(df,on=validation.KEYS,how='left',validate='1:1',maintain_order='left')['score'].to_numpy()
        if len(df)!=len(frame) or not np.isfinite(arr).all(): raise ValueError(f'Bad donor file {p}')
        matrices.append(ndtri((blend.midrank(arr,test['rowfeed'])-.5)/sz))
    return np.column_stack(matrices).astype('f')


class Student(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.item=nn.Linear(128,36)
        self.query=nn.Linear(128,36)
        self.body=nn.Sequential(nn.Linear(width+36*7,128),nn.LayerNorm(128),nn.SiLU(),
                                nn.Linear(128,64),nn.SiLU(),nn.Linear(64,2))

    def forward(self,x,iv,hv,q):
        i=self.item(iv); h=self.item(hv)
        qs=self.query(q)
        cross=(qs*i.unsqueeze(1)).flatten(1)
        return self.body(torch.cat([x,i,h,i*h,cross],1))


def predict_batch(model,data,r):
    rfeed=data['rowfeed'][r]
    def vec(x):
        return torch.from_numpy(x).to(dtype=torch.float32).mul_(.089)
    return model(torch.from_numpy(data['x'][r]),vec(data['cv'][r]),vec(data['near'][r]),vec(data['view'][rfeed]))


def predict(model,data):
    model.eval()
    arr=np.empty((len(data['x']),2),dtype='f')
    with torch.inference_mode():
        for i in range(0,len(arr),BATCH*2):
            sl=slice(i,i+BATCH*2)
            arr[sl]=predict_batch(model,data,sl).numpy()
    return arr


def residual_prior(test,val,trainrows,test_residual):
    """Empirical item intercepts from disjoint teacher-labelled test buyers, shrunk toward zero."""
    tritem=test['keys'][trainrows,1]
    ident,cnt=np.unique(tritem,return_counts=True)
    loc=np.searchsorted(ident,tritem)
    avg=np.column_stack([np.bincount(loc,weights=test_residual[trainrows,j])/(cnt+4) for j in range(2)]).astype('f')
    ret=[]
    for d in (test,val):
        i=d['keys'][:,1]; where=np.searchsorted(ident,i); keep=(where<len(ident)) & (ident[np.minimum(where,len(ident)-1)]==i)
        corr=np.zeros((len(i),2),dtype='f');corr[keep]=avg[where[keep]]
        print('item coverage',len(i), np.round(keep.mean(),4),flush=True)
        ret.append(corr)
    return ret


def run():
    torch.set_num_threads(3); torch.manual_seed(130)
    test=prepare('test'); val=prepare('val')
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),val['tab'],val['rowfeed'],val['keys'])
    masks=blend.wave_masks(val['tab'])
    test_u=test['tab']['user_id'].to_numpy(); val_u=val['tab']['user_id'].to_numpy()
    groups=np.where(test_u>0,test_u,-1-test['tab']['feed_id'].to_numpy().astype('i8'))
    buckets=pl.Series(groups).hash(3077).to_numpy()%5
    fit=(buckets!=0) & ~np.isin(test_u,val_u[val_u>0])
    hidden=buckets==0; tr=fit[test['rowfeed']]; ho=hidden[test['rowfeed']]
    students=Student(len(test['names']))
    donor=donor_scores(test); y=donor-test['base'][:,None]
    indices=np.flatnonzero(tr)
    rng=np.random.default_rng(413)
    sample=rng.choice(indices,size=min(150000,len(indices)),replace=False)
    mean=test['x'][sample].mean(0,dtype='d').astype('f'); sd=np.maximum(test['x'][sample].std(0,dtype='d'),1e-6).astype('f')
    for d in (test,val):
        for start in range(0,len(d['x']),65536):
            sl=slice(start,start+65536)
            d['x'][sl]=np.clip((d['x'][sl]-mean)/sd,-6,6)
    loss_weight=1+1.25*(donor.mean(1)>.9)
    loss_weight=loss_weight.astype('f')
    optimizer=torch.optim.AdamW(students.parameters(),lr=.001,weight_decay=.002)
    history=[]; best=1e10
    for epoch in range(7):
        students.train()
        if epoch in [4,6]:
            for group in optimizer.param_groups: group['lr']*=.5
        for ids in np.array_split(rng.permutation(indices),int(np.ceil(len(indices)/BATCH))):
            out=predict_batch(students,test,ids)
            loss=(torch.square(out-torch.from_numpy(y[ids]))*torch.from_numpy(loss_weight[ids,None])).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        ids=np.flatnonzero(ho)[::3]
        students.eval()
        with torch.inference_mode():
            ph=np.concatenate([predict_batch(students,test,j).numpy() for j in np.array_split(ids,int(np.ceil(len(ids)/BATCH)))])
        rmse=np.sqrt(np.mean((y[ids]-ph)**2,axis=0))
        history.append(rmse.tolist())
        print(epoch+1,'hold external residual rmse',rmse,flush=True)
        if rmse.mean()<best:
            best=rmse.mean(); sd_best={key:v.detach().clone() for key,v in students.state_dict().items()}
    students.load_state_dict(sd_best)
    torch.save(dict(model=sd_best,means=torch.tensor(mean),stds=torch.tensor(sd),features=test['names']),scores.OUT/'distill-student.pt')
    pt=predict(students,test);pv=predict(students,val)
    ic,it=residual_prior(test,val,tr,y-pt)
    # The donor-group holdout alone chooses the amount of item shrinkage.
    errors={w:float(np.mean((y[ho]-pt[ho]-w*ic[ho])**2)) for w in [0,.5,1.0,2.0]}
    itemweight=min(errors,key=errors.get)
    # Predictions for the pseudo-trained subset are an in-sample approximation to test teacher scores.
    cc=pv+itemweight*it;tc=pt+itemweight*ic
    e=masks['early'];er=e[val['rowfeed']]
    grid={}
    for weight in [0,.25,.5,.75,1,1.25]:
        score=val['base'][er]+weight*cc[er].mean(1)
        grid[weight]=float(scores.pack(score,labels['target'].to_numpy()[er],val['tab'].filter(e),np.ones(e.sum(),bool)).mean())
    vote=max(grid,key=grid.get)
    v=val['base']+vote*cc.mean(1);t=test['base']+vote*tc.mean(1)
    scores.save('external-residual','val',v,val['keys'])
    receipt=scores.save('external-residual','test',t,test['keys'])
    # Save the raw proxy to permit independent combinations with new validation candidates.
    for d, correction,split in [(val,cc,'val'),(test,tc,'test')]:
        np.save(scores.OUT/f'proxy-{split}.npy',d['base']+correction.mean(1),allow_pickle=False)
    waves,sig=scores.official_report(labels,v,val['tab'],val['rowfeed'],masks)
    raw, _=scores.official_report(labels,val['base']+cc.mean(1),val['tab'],val['rowfeed'],masks)
    summary=dict(train_test_teacher_feeds=int(fit.sum()),withheld_test_teacher_feeds=int(hidden.sum()),training_click_labels=0,
                 epochs=len(history),rmse=history,item_mse=errors,item_weight=itemweight,early_grid=grid,
                 residual_vote=vote,waves=waves,full_proxy_waves=raw,official=sig,test=receipt)
    (scores.OUT/'distill.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)

if __name__=='__main__': run()
