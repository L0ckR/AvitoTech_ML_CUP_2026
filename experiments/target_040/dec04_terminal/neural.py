"""Fit click risk sets with trainable personalized embedding interactions."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import polars as pl
import torch
from torch import nn
from ..fdx_pilot import blend, verify
from ..dec04_exposure import fit
from ..dec04_stack import scores
from .scale import OUT
from .teacher import SCALE,source_teachers,normalize

AREA=OUT/str(SCALE); NET=AREA/'neural';B=1024


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)


def quant(x):
    return np.rint(unit(x)*127).astype('i1')


def prepare(split):
    d=blend.FLAT/split; td=NET/split;td.mkdir(parents=True,exist_ok=True)
    t=pl.read_parquet(d/'feeds.parquet')
    if split=='train':
        ids=np.load(AREA/'source-ids.npy');selected=np.load(AREA/'selected-rows.npy')
    else:
        ids=np.arange(len(t));selected=np.arange(t['M'].sum())
    co=t['cand_off'].to_numpy()[ids];sz=t['M'].to_numpy()[ids]
    lo=np.searchsorted(selected,co); hi=np.searchsorted(selected,co+sz)
    assert np.sum(hi-lo)==len(selected)
    q=np.zeros((len(ids),4,128),dtype='i1');edge=np.lib.format.open_memmap(td/'edge.work.npy','w+',dtype='i1',shape=(len(selected),2,128))
    hiid=np.load(d/'hist_emb_idx.npy',mmap_mode='r');ciid=np.load(d/'cand_emb_idx.npy',mmap_mode='r')
    uv=np.load(d/'user_emb.npy',mmap_mode='r');eg=blend.TEMPLATE.parent/split/'item_embeddings'
    bank=np.memmap(eg/'data.memmap',dtype='i1',mode='r',shape=tuple(json.loads((eg/'data.meta').read_text())['shape']))
    for j,(f,o,n,h,m) in enumerate(t[ids].select('fidx','cand_off','M','hist_off','H').iter_rows()):
        sl=slice(lo[j],hi[j])
        if sl.start==sl.stop:continue
        all_ci=ciid[o:o+n];can=unit(bank[np.maximum(all_ci,0)].astype('f'));can[all_ci<0]=0
        q[j,0]=quant(uv[f].astype('f'));q[j,1]=quant(can.mean(0))
        c=can[selected[sl]-o];edge[sl,0]=quant(c);hist_ids=hiid[h:h+m];ok=hist_ids>=0
        if ok.any():
            hist=unit(bank[hist_ids[ok]].astype('f'))
            q[j,2]=quant(hist.mean(0));q[j,3]=quant(np.average(hist,axis=0,weights=1/np.sqrt(1+np.flatnonzero(ok))))
            s=c@hist.T;att=np.exp(12*(s-s.max(1,keepdims=True)))
            edge[sl,1]=quant(att@hist)
        else:edge[sl,1]=0
        if j and j%32768==0:print('prepared',split,j,flush=True)
    edge.flush();del edge;(td/'edge.work.npy').replace(td/'edge.npy')
    np.save(td/'feed.npy',np.repeat(np.arange(len(ids),dtype='i4'),hi-lo));np.save(td/'query.npy',q)
    print(split,len(selected),flush=True)


def load(split,norm=None):
    td=NET/split
    if split=='train':
        info=json.loads((fit.OUT/'train/info.json').read_text());raw=np.load(AREA/'input.npy',mmap_mode='r')
        x=fit.prepare_x(raw,info)
    else:
        raw,info,_=fit.matrix(split); x=fit.prepare_x(raw,info)
    if norm is None:
        i=np.random.default_rng(952).choice(len(x),120000,replace=False)
        norm=(x[i].mean(0,dtype='d').astype('f'),np.maximum(x[i].std(0,dtype='d'),.02).astype('f'))
    for i in range(0,len(x),65536):
        sl=slice(i,i+65536);x[sl]=np.clip((x[sl]-norm[0])/norm[1],-6,6)
    return dict(x=x,edge=np.load(td/'edge.npy'),feed=np.load(td/'feed.npy'),query=np.load(td/'query.npy')),norm


class Net(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.i=nn.Linear(128,36); self.q=nn.Linear(128,36)
        self.body=nn.Sequential(nn.Linear(width+36*7,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.10),
                                nn.Linear(128,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,data,idx):
        def vec(a):return torch.from_numpy(a).float()*.089
        tab=torch.from_numpy(data['x'][idx]);edge=vec(data['edge'][idx]);q=self.q(vec(data['query'][data['feed'][idx]]))
        i=self.i(edge[:,0]);h=self.i(edge[:,1])
        return self.body(torch.cat([tab,i,h,i*h,(q*i.unsqueeze(1)).flatten(1)],1)).flatten()


@torch.inference_mode()
def pred(model,data):
    model.eval()
    out=np.empty(len(data['x']),'f')
    for s in range(0,len(out),8192):
        sl=slice(s,s+8192);out[sl]=model(data,sl).numpy()
    return out


def train_epoch(model,data,opt,gr,offset,rng):
    order=rng.permutation(len(gr['sizes']))
    st=np.cumsum(gr['sizes'])-gr['sizes'];slots=np.arange(gr['sizes'].max())[None,:]
    for ib in range(0,len(order),B):
        b=order[ib:ib+B];valid=slots<gr['sizes'][b,None]
        r=gr['indices'][st[b,None]+np.where(valid,slots,0)];idx=r.reshape(-1)
        p=model(data,idx).reshape(len(b),-1)+torch.from_numpy(offset[r])
        lp=p.masked_fill(~torch.from_numpy(valid),-1e4).log_softmax(1)
        loss=-(lp[:,0]*torch.from_numpy(gr['w'][b])).mean()
        if not torch.isfinite(loss):raise ValueError('Nonfinite matched loss')
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),4);opt.step()


def run():
    torch.set_num_threads(3);torch.manual_seed(392)
    train,norm=load('train');val,_=load('val',norm)
    gr=dict(np.load(AREA/'hybrid-groups.npz'));loc=np.cumsum(gr['sizes'])-gr['sizes']
    assert np.all(gr['y'][loc]==1) and int(gr['y'].sum())==len(loc)
    table,r,keys=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),table,r,keys)
    y=labels['target'].to_numpy();masks=blend.wave_masks(table);e=masks['early'];er=e[r];ons=np.ones(e.sum(),bool)
    n=table['M'].to_numpy()
    ab={}
    ab['fdx']=normalize(np.load(blend.CACHE/'fdx-pilot-all/fdx-val.npy'),n)
    ab['stack']=normalize(np.load(scores.OUT/'residual-val.npy'),n)
    ab['corrected']=normalize(np.load(fit.OUT/'corrected-val.npy'),n)
    vteachers=[normalize(np.load(blend.CACHE/f'fdx-pilot-all/{p}-val.npy'),n) for p in ['baseline','teacher']]
    teacher=np.mean(vteachers,axis=0)
    m=Net(train['x'].shape[1]);states={};curves={}
    for method in ['cold','warm']:
        if method=='cold':
            offset=np.zeros(len(train['x']),'f')
        else:
            offset=np.mean(source_teachers('full'),axis=0)
            nn.init.zeros_(m.body[-1].weight);nn.init.zeros_(m.body[-1].bias)
        opt=torch.optim.AdamW(m.parameters(),lr=.0008 if method=='cold' else .0003,weight_decay=.012)
        rng=np.random.default_rng(856); grid={}
        for epoch in range(1,4):
            m.train()
            if epoch==3:
                for pg in opt.param_groups:pg['lr']*=.4
            train_epoch(m,train,opt,gr,offset,rng)
            vp=pred(m,val)
            np.save(NET/f'{method}-{epoch}-val.npy',vp);torch.save(m.state_dict(),NET/f'{method}-{epoch}.pt')
            for name,base in ab.items():
                if method=='cold':
                    cand=normalize(vp,n);controls=[0,.0625,.125,.25,.5,1.0]
                else:
                    cand=vp;controls=[0,.125,.25,.5,1.,1.5]
                for w in controls:
                    p=(1-w)*base+w*cand if method=='cold' else base+w*cand
                    grid[name,epoch,w]=float(scores.pack(p[er],y[er],table.filter(e),ons).mean())
            print(method,epoch,'independent early',float(scores.pack((vp if method=='cold' else teacher+vp),y,table,e).mean()),flush=True)
        for name in ab:
            states[method,name]=max((q for q in grid if q[0]==name),key=grid.get)
        if method=='cold':
            # Select the standalone cold model using early only.
            early_scores={ep:float(scores.pack(np.load(NET/f'cold-{ep}-val.npy'),y,table,e).mean()) for ep in range(1,4)}
            states['cold','native']=('native',max(early_scores,key=early_scores.get),1.)
        curves[method]={str(k):v for k,v in grid.items()}
    del train,val
    result={}
    for split in ['val','test']:
        if split=='test':
            data,_=load('test',norm);table,r,keys=blend.load_split(blend.FLAT,'test',scores.ALIGN['test']);n=table['M'].to_numpy()
            ab['fdx']=normalize(np.load(blend.CACHE/'fdx-pilot-all/fdx-test.npy'),n)
            ab['stack']=normalize(np.load(scores.OUT/'residual-test.npy'),n)
            ab['corrected']=normalize(np.load(fit.OUT/'corrected-test.npy'),n)
        already={}
        for (method,name),(_,ep,w) in states.items():
            src=(method,ep)
            if src not in already:
                if split=='val':vp=np.load(NET/f'{method}-{ep}-val.npy')
                else:
                    m.load_state_dict(torch.load(NET/f'{method}-{ep}.pt',map_location='cpu',weights_only=True));vp=pred(m,data)
                already[src]=normalize(vp,n) if method=='cold' else vp
            cand=already[src]
            p=cand if name=='native' else ((1-w)*ab[name]+w*cand if method=='cold' else ab[name]+w*cand)
            tag=f'{method}-{name}'
            np.save(NET/f'{tag}-{split}.npy',p)
            if split=='val':
                waves,sig=scores.official_report(labels,p,table,r,masks)
                result[tag]=dict(epoch=ep,weight=w,waves=waves,scorer=sig)
                if name!='native':
                    b=scores.pack(ab[name],y,table,masks['all']);v=scores.pack(p,y,table,masks['all'])
                    result[tag]['paired']={wave:blend.pair(v[mask],b[mask],table['user_id'].to_numpy()[mask],table['feed_id'].to_numpy()[mask]) for wave,mask in masks.items()}
                print(tag,ep,w,waves,flush=True)
            elif name in ('stack','native') or method=='cold':
                result[tag]['test']=blend.serialize_submission(NET/f'{tag}-submission.parquet',p,keys,blend.TEMPLATE)
    summary=dict(sample=json.loads((AREA/'sample.json').read_text()),arms=result,early_grid=curves)
    for p in [NET/'results.json',Path(__file__).parent/'neural.json']:p.write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','fit']);args=p.parse_args()
    if args.stage=='fit':run()
    else:
        for split in ('train','val','test'):prepare(split)
