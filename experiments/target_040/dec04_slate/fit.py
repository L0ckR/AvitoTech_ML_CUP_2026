"""Fit a small slate-level residual ranker with buyer-disjoint target-domain supervision."""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import polars as pl
import torch
from torch import nn
from avito_ranker.metrics import ndcg_per_feed
from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_signal.collaborative import DISK
from ..fdx_pilot import blend, verify

OUT=HOST/'dec04_slate'
BASIC={
    'content':C/'dec04_neural/content/source-{s}.npy',
    'e125':C/'dec04_neural/e125-checkpoints/source-{s}.npy',
    'matched':HOST/'dec04_terminal/scaled/131072/neural/cold-native-{s}.npy',
    'priors':HOST/'dec04_bounded_features/priors-{s}.npy',
}
FROZEN={'fdx':C/'fdx-pilot-all/fdx-{s}.npy','t1':C/'fdx-pilot-all/baseline-{s}.npy',
        't2':C/'fdx-pilot-all/teacher-{s}.npy','proxy':HOST/'dec04_token_distill/independent-{s}.npy'}
EPOCHS=(2,5,9)

def design(split,mode):
    full=mode=='historical'
    meta,off,n,g=layout(split)
    cols=[]
    def z(v):
        v=np.asarray(v,dtype='f4')
        mean=np.add.reduceat(v,off,dtype='f8')/n
        x=v-mean[g]
        sd=np.sqrt(np.add.reduceat(x*x,off)/n).clip(.01)
        return (x/sd[g]).clip(-6,6).astype('f4')
    paths=dict(BASIC)
    if full:paths.update(FROZEN)
    if mode=='previous20':
        for key,member in [('fdx','fdx'),('t1','baseline'),('t2','teacher')]:
            paths[key]=C/f'fdx-20pct/{member}-{{s}}.npy'
    src={k:z(np.load(str(path).format(s=split))) for k,path in paths.items()}
    for k,a in src.items():
        cols.extend((a,np.minimum(3,np.maximum.reduceat(a,off)[g]-a)))
    base=.55*src['e125']+.30*src['content']+.15*src['matched']
    if full:base=.6*src['fdx']+.15*src['t1']+.15*src['t2']+.1*src['proxy']
    if mode=='previous20':base=.6*src['fdx']+.15*src['t1']+.15*src['t2']+.1*src['e125']
    a=np.load(HOST/f'dec04_bounded_features/{split}-priors.npy',mmap_mode='r')
    b=np.load(DISK/f'{split}-graph.npy',mmap_mode='r')
    c=np.load(C/f'dec04_signal/{split}-semantic.npy',mmap_mode='r')
    d=np.load(C/f'dec04_signal/{split}-features.npy',mmap_mode='r')
    continuous=np.load(HOST/f'dec04_transition/{split}-features.npy',mmap_mode='r')
    for matrix in (a,b,c,d,continuous):
        cols.extend(z(matrix[:,j]) for j in range(matrix.shape[1]))
    for k in range(1,6):cols.append(z(np.nan_to_num(np.load(blend.FLAT/split/f'cand_f{k}.npy'))))
    cat=np.load(blend.FLAT/split/'cand_category_id.npy').astype('i8')
    cell=g.astype('i8')*54+cat
    inv=np.bincount(cell,minlength=len(n)*54).clip(1)
    for k in (('fdx','e125','content') if mode!='strict' else ('e125','content','matched')):
        # Competing items in the same category often explain residual errors among the best few.
        a=src[k]; total=np.bincount(cell,weights=np.exp(a),minlength=len(inv))
        cols.extend((a-np.log(total[cell]),np.log(total[cell]/inv[cell])))
    cols.extend((np.log(n[g])/5,np.log1p(inv[cell])/5,np.log1p(meta['H'].to_numpy()[g])/5))
    if full:
        token=np.load(HOST/f'dec04_readout/fdx-{split}.npy',mmap_mode='r')
        for j in range(2,58,2):
            cols.extend((z(token[:,j]),z(token[:,j].astype('f4')-token[:,j+58])))
    x=np.column_stack(cols).astype('f4')
    if not np.isfinite(x).all():raise ValueError('Nonfinite slate features')
    return meta,off,n,g,torch.from_numpy(x),torch.from_numpy(base.astype('f4'))

class Model(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.token=nn.Sequential(nn.Linear(width,32),nn.LayerNorm(32),nn.SiLU(),nn.Dropout(.15))
        self.output=nn.Sequential(nn.Linear(32*3,24),nn.SiLU(),nn.Dropout(.15),nn.Linear(24,1))
        nn.init.zeros_(self.output[-1].weight);nn.init.zeros_(self.output[-1].bias)

    def forward(self,x,base,grp,count):
        h=self.token(x)
        # One summary reflects the entire offer. One focuses on likely top-ranked items.
        u=h.new_zeros((len(count),32)).index_add_(0,grp,h)/count[:,None]
        p=torch.exp(base.clamp(-6,6))
        total=h.new_zeros(len(count)).index_add_(0,grp,p).clamp_min(.01)
        top=h.new_zeros((len(count),32)).index_add_(0,grp,h*p[:,None])/total[:,None]
        delta=2*torch.tanh(self.output(torch.cat((h,h-u[grp],h*top[grp]),1)).squeeze(1)/2)
        return base+delta,delta

def batches(ids,off,n,limit=96):
    for i in range(0,len(ids),limit):
        feeds=ids[i:i+limit];sizes=n[feeds]
        group=np.repeat(np.arange(len(feeds)),sizes)
        rows=np.arange(sizes.sum())+(off[feeds]-(np.cumsum(sizes)-sizes))[group]
        yield torch.from_numpy(rows),torch.from_numpy(group),torch.from_numpy(sizes)

@torch.inference_mode()
def pred(model,x,base,off,n,ids,score=None):
    if score is None:score=np.full(len(base),np.nan,dtype='f4')
    model.eval()
    for rows,g,count in batches(ids,off,n,128):score[rows.numpy()]=model(x[rows],base[rows],g,count)[0].numpy()
    return score

def fit(x,base,off,n,y,ids,epochs,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    model=Model(x.shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.025)
    states={}
    for epoch in range(1,max(epochs)+1):
        model.train()
        for rows,g,count in batches(rng.permutation(ids),off,n):
            score,delta=model(x[rows],base[rows],g,count)
            yy=y[rows]; size=len(count)
            pos=torch.zeros(size).index_add_(0,g,yy)
            feasible=pos>0
            mass=torch.zeros(size).index_add_(0,g,torch.exp(score.clamp(-10,10)))
            # IDCG adjusts the total weight assigned to each observed positive.
            idcg=torch.cumsum(torch.log2(torch.arange(2,2+int(pos.max())+1)).reciprocal(),0)
            w=(pos/idcg[(pos.long()-1).clamp_min(0)]).clamp(.5,3)
            ce=torch.log(mass.clamp_min(.0001))-torch.zeros(size).index_add_(0,g,score*yy)/pos.clamp_min(1)
            loss=(ce[feasible]*w[feasible]).mean()+.04*delta.square().mean()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        if epoch in epochs:states[epoch]=copy.deepcopy(model.state_dict())
    return states

def main(mode):
    torch.set_num_threads(2)
    full=mode=='historical'
    folder=OUT/mode;folder.mkdir(parents=True,exist_ok=True)
    t,off,n,g,x,base=design('val',mode)
    tt,to,tn,tg,xt,bt=design('test',mode)
    u,f,ts=[t[k].to_numpy() for k in ('user_id','feed_id','timestamp')]
    early=(ts>validation.FIT_END)&(ts<=validation.TUNE_END)
    late=ts>validation.TUNE_END
    testusers=tt['user_id'].to_numpy()
    forbidden=np.r_[u[early|late],testusers]
    hist=np.flatnonzero((ts<=validation.FIT_END)&~np.isin(u,forbidden[forbidden>0]))
    y=torch.from_numpy(np.load(blend.FLAT/'val/cand_target.npy').astype('f4'))
    val_cache=HOST/'dec04_ensemble'/('historical' if full else 'strict-e125-source')
    anchor={k:np.load(val_cache/f'{k}-val.npy') for k in ('temporal','oof')}
    at=np.load(val_cache/'test.npy')
    if mode=='previous20':
        # A train-only anchor, independent of all validation folds.
        anchor={k:base.numpy() for k in ('temporal','oof')}
        at=bt.numpy()
    ys=y.numpy()
    train=fit(x,base,off,n,y,hist,EPOCHS,6101)
    model=Model(x.shape[1])
    grid={}; saved={}
    for ep,state in train.items():
        model.load_state_dict(state)
        p=pred(model,x,base,off,n,np.flatnonzero(early|late))
        saved[ep]=p
        en=n[early]; er=early[g]
        for w in (0.,.20,.50,.75,1.):
            a=(1-w)*anchor['temporal'][er]+w*p[er]
            grid[ep,w]=float(ndcg_per_feed(a,ys[er],en.cumsum()-en,en).mean())
    ep,w=max(grid,key=grid.get)
    # The standalone network is additionally selected without any ensemble weight.
    solo=max(EPOCHS,key=lambda ep:grid[ep,1.])
    print(mode,'temporal early choice',ep,w,solo,flush=True)
    fold=pl.Series(np.where(u>0,u,-1-f.astype('i8'))).hash(7039).to_numpy()%5
    tm={k:base.numpy().copy() for k in (ep,solo)}
    for k in tm:tm[k][(early|late)[g]]=saved[k][(early|late)[g]]
    oo={k:np.full(len(y),np.nan,'f4') for k in tm}
    test={k:np.zeros(len(bt),'f4') for k in tm}
    for k in range(5):
        tr=np.flatnonzero((fold!=k)&~np.isin(u,testusers[testusers>0]))
        he=np.flatnonzero(fold==k)
        if np.intersect1d(u[tr][u[tr]>0],u[he]).size:raise ValueError('Buyer overlap')
        fitted=fit(x,base,off,n,y,tr,tuple(tm),6110+k)
        for e in tm:
            model.load_state_dict(fitted[e]);pred(model,x,base,off,n,he,oo[e])
            test[e]+=pred(model,xt,bt,to,tn,np.arange(len(tn)))/5
        print(mode,'fold',k,flush=True)
    keys=np.column_stack((t['feed_id'].to_numpy()[g],np.load(blend.FLAT/'val/cand_item_id.npy')))
    tk=np.column_stack((tt['feed_id'].to_numpy()[tg],np.load(blend.FLAT/'test/cand_item_id.npy')))
    lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),t,g,keys)
    scorer,sig=validation.organizer_scorer(C/'baseline.zip')
    result={'temporal_fit':len(hist),'selected_epoch':ep,'selected_weight':w,'standalone_epoch':solo,
            'early_grid':{str(k):v for k,v in grid.items()},'organizer':sig,'values':{}}
    for arm,a,b,c in [('standalone',tm[solo],oo[solo],test[solo]),
                      ('blended',(1-w)*anchor['temporal']+w*tm[ep],(1-w)*anchor['oof']+w*oo[ep],(1-w)*at+w*test[ep])]:
        if not all(np.isfinite(v).all() for v in (a,b,c)):raise ValueError('Incomplete outputs')
        for s,v in [('temporal-val',a),('oof-val',b),('test',c)]:np.save(folder/f'{arm}-{s}.npy',v)
        report={}
        for tag,p,mask in [('early',a,early),('late',a,late),('all',b,np.full(len(n),True))]:
            report[tag]=float(scorer(lab.select('feed_id','target').with_columns(pl.Series('score',p)).filter(mask[g]))['ndcg'])
        report['test']=blend.serialize_submission(folder/f'{arm}-submission.parquet',c,tk,blend.TEMPLATE)
        result['values'][arm]=report
        print(mode,arm,report,flush=True)
    (folder/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    args=argparse.ArgumentParser();args.add_argument('mode',choices=('strict','historical','previous20'))
    main(args.parse_args().mode)
