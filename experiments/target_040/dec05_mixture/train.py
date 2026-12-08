"""Fit a probability mixture on complete randomized feeds and cross-fit by buyer."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import zscore
from ..dec04_signal.competition import load
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import write_array
from ..dec05_gradient.select import buyer_fold

OUT = HOST / 'dec05_mixture'
SEED = 120516
EPOCHS = 6
FAMILIES = ('constant', 'permuted', 'conditional')


def parent_files(provenance, split):
    suffix = f'-{split}.npy'
    names = [(C/'dec04_neural/e125-checkpoints','source'),
             (C/'dec04_neural/e125-density/density-covis','source'),
             (HOST/'dec04_native/warm-covis','covis'), (HOST/'dec05_joint','joint'),
             (C/'dec04_neural/content','source'), (HOST/'dec04_bounded_covis/shift-tree','density')]
    if provenance == 'historical':
        names += [(C/'fdx-pilot-all',tag) for tag in ('fdx','teacher','baseline')]
    return [p/(tag+suffix) for p,tag in names]


class Panel:
    def __init__(self, split, provenance):
        f, self.off, self.n, g = layout(split)
        self.names = parent_files(provenance, split)
        s = np.stack([zscore(np.load(p),self.n).clip(-6,6) for p in self.names],axis=1)
        self.s = torch.from_numpy(s)
        extras = np.load(HOST/f'dec04_bounded_covis/readout/{split}-features.npy',mmap_mode='r')
        cols = [zscore(extras[:,j],self.n).clip(-5,5) for j in range(8)]
        cols += [zscore(np.nan_to_num(load(split,f'cand_f{k}'),nan=0.),self.n).clip(-5,5) for k in (1,3,4,5)]
        raw_click = np.load(HOST/f'dec04_streams/{split}-source-controls.npy', mmap_mode='r')
        cols.append(zscore(raw_click[:,0],self.n).clip(-5,5))
        self.x = torch.from_numpy(np.stack(cols,axis=1))
        gap = s.std(1)
        selected = np.argmax(s,axis=1)
        # Each value is computable at serving time, using the current slate alone.
        conf = np.maximum.reduceat(s,self.off,axis=0)
        q = np.column_stack((np.log1p(self.n)/2.-2., np.log1p(f['H'].to_numpy())/2.-2.,
                             f['user_id'].to_numpy()==0, np.add.reduceat(gap,self.off)/self.n,
                             np.maximum.reduceat(gap,self.off), conf.mean(1)-2.5, conf.std(1),
                             np.add.reduceat((selected==1).astype('f4'),self.off)/self.n))
        self.q = torch.from_numpy(q.astype('f4').clip(-4,4))
        strata=np.digitize(self.n,[25,50,100,180])
        permutation=np.arange(len(self.n))
        rng=np.random.default_rng(SEED+int(split=='test'))
        for st in np.unique(strata):
            ids=np.flatnonzero(strata==st)
            permutation[ids]=rng.permutation(ids)
        self.permuted=self.q[permutation]
        self.y=torch.from_numpy(np.array(load('val','cand_target'),'f4')) if split=='val' else None

    def batch(self, ids, family):
        ns=self.n[ids]
        slots=np.arange(ns.max())
        mask=slots[None,:]<ns[:,None]
        rows=self.off[ids,None]+np.where(mask,slots,0)
        context=self.permuted if family=='permuted' else self.q
        return rows, torch.from_numpy(mask), self.s[rows], self.x[rows], context[ids]


class Mixture(nn.Module):
    def __init__(self, panel, family):
        super().__init__()
        n = panel.s.shape[-1]
        self.inverse_temp=nn.Parameter(torch.full((n,),.3))
        self.bias=nn.Parameter(torch.zeros(n))
        self.residual=nn.Parameter(torch.zeros(panel.x.shape[1]))
        self.gate=nn.Linear(panel.q.shape[-1],n,bias=False) if family!='constant' else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)

    def forward(self, s, x, q, m):
        logits=s*(.25+F.softplus(self.inverse_temp))
        temp=F.log_softmax(logits.masked_fill(~m[:,:,None],-1.e4),dim=1)
        gates=self.bias[None,:] if self.gate is None else self.bias[None,:]+self.gate(q)
        logw=F.log_softmax(gates,dim=-1)
        mix=torch.logsumexp(temp+logw[:,None],dim=2)
        return (mix+x@self.residual).masked_fill(~m,-1.e4)


def fit(panel, ids, family):
    torch.manual_seed(SEED)
    model=Mixture(panel,family)
    opt=torch.optim.AdamW(model.parameters(),lr=.025,weight_decay=.025)
    rng=np.random.default_rng(SEED)
    for i in range(EPOCHS):
        # Bucket by slate size to keep the padding small; randomize buckets and slates.
        shuffled=rng.permutation(ids)
        batches=[]
        for start in range(0,len(ids),512):
            block=shuffled[start:start+512]
            order=block[np.argsort(panel.n[block],kind='stable')]
            batches.extend(order[j:j+96] for j in range(0,len(order),96))
        for batch in rng.permutation(len(batches)):
            feed=batches[batch]
            rows,m,s,x,q=panel.batch(feed,family)
            y=panel.y[rows]*m
            count=y.sum(1)
            discounts=1./torch.log2(torch.arange(m.shape[1],dtype=torch.float32)+2.)
            idcg=torch.where(torch.arange(m.shape[1])[None]<count[:,None], discounts[None], 0.).sum(1).clamp_min(1.)
            pred=model(s,x,q,m)
            loss=-(y*F.log_softmax(pred,dim=1)).sum(1).div(idcg).mean()
            loss=loss+.012*model.residual.square().sum()
            if model.gate is not None:
                loss=loss+.03*model.gate.weight.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
        for group in opt.param_groups:
            group['lr']*=.82
    return model.eval()


@torch.inference_mode()
def predict(model,panel,ids,family,out):
    order=ids[np.argsort(panel.n[ids],kind='stable')]
    for start in range(0,len(ids),96):
        batch=order[start:start+96]
        rows,m,s,x,q=panel.batch(batch,family)
        pred=model(s,x,q,m)
        out[rows[m.numpy()]]=pred[m].numpy()


def run(provenance):
    folder=OUT/provenance
    folder.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    val,test=[Panel(s,provenance) for s in ('val','test')]
    f,eligible,_=temporal_split()
    fold=buyer_fold(f['user_id'].to_numpy(),f['feed_id'].to_numpy(),3)
    all_feeds=np.arange(len(val.n))
    test_feeds=np.arange(len(test.n))
    receipt=dict(source_checkpoints=[str(p) for p in val.names],fit_earlier_feeds=len(eligible),
        buyer_folds=3,epochs=EPOCHS,target='click divided by ideal DCG',seed=SEED,weights={})
    for family in FAMILIES:
        temporal=np.full(val.n.sum(),np.nan,'f4')
        testpred=np.full(test.n.sum(),np.nan,'f4')
        model=fit(val,eligible,family)
        predict(model,val,all_feeds,family,temporal)
        predict(model,test,test_feeds,family,testpred)
        receipt['weights'][family]=dict(weights=torch.softmax(model.bias.detach(),0).tolist(),
            inv_temperature=(.25+F.softplus(model.inverse_temp.detach())).tolist())
        pred=temporal.copy()
        for k in range(3):
            fit_ids=eligible[fold[eligible]!=k]
            held=eligible[fold[eligible]==k]
            model=fit(val,fit_ids,family)
            predict(model,val,held,family,pred)
        if not (np.isfinite(pred).all() and np.isfinite(testpred).all() and np.isfinite(temporal).all()):
            raise ValueError('Missing predictions')
        for s,v in [('oof',pred),('temporal',temporal),('test',testpred)]:
            write_array(folder/f'{family}-{s}.npy',v)
        print(provenance,family,flush=True)
    (folder/'fit.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    for provenance in ('strict','historical'):
        run(provenance)
