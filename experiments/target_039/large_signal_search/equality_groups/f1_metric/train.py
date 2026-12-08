"""Learn a symmetric item metric and compare it with strong same-input tree tests on unseen listings."""
import json
import numpy as np
import lightgbm as lgb
import torch
from torch import nn
from torch.nn import functional as F
from .prepare import HERE,WORK


class Metric(nn.Module):
    def __init__(self):
        super().__init__()
        self.basis=nn.Linear(128,64,bias=False)
        self.mlp=nn.Sequential(nn.Linear(128,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.12),nn.Linear(192,64))
        self.offset=nn.Parameter(torch.zeros(64))
    def encode(self,x):
        return F.normalize(self.basis(x*8)+self.mlp(x*8)+self.offset,dim=-1)


def pair_features(a,b,full):
    product=a*b;difference=np.abs(a-b)
    scalar=np.column_stack((product.sum(1),difference.mean(1),difference.max(1),
                           np.partition(difference,(-2,-4,-8),axis=1)[:,[-2,-4,-8]],
                           product.reshape(-1,16,8).sum(-1),
                           difference.reshape(-1,16,8).mean(-1)))
    return np.column_stack((scalar,product,difference,(a+b)*.5)).astype('f4') if full else scalar.astype('f4')


def tree(vec,train,test,full):
    # Expose exactly the same positive and two hard negatives as the Siamese network.
    nn=len(train);a=np.repeat(train[:,0],3);b=train[:,1:4].reshape(-1);y=np.tile([1,0,0],nn)
    cols=pair_features(vec[a[:1]],vec[b[:1]],full).shape[1];x=np.empty((len(a),cols),np.float32)
    for start in range(0,len(a),32768):
        sl=slice(start,start+32768);x[sl]=pair_features(vec[a[sl]],vec[b[sl]],full)
    data=lgb.Dataset(x,label=y,group=np.full(nn,3),free_raw_data=True)
    params=dict(objective='lambdarank',lambdarank_truncation_level=3,learning_rate=.06,num_leaves=31,
          min_data_in_leaf=80,lambda_l2=3,max_bin=63,num_threads=3,deterministic=True,force_col_wise=True,
          feature_fraction=.8,metric='None',verbosity=-1,seed=9381)
    model=lgb.train(params,data,num_boost_round=180)
    model.save_model(str(WORK/('tree_full.txt' if full else 'tree_summary.txt')))
    p=[]
    for idx in (1,2,3):p.append(model.predict(pair_features(vec[test[:,0]],vec[test[:,idx]],full),num_threads=3))
    return np.column_stack(p)


def fit_net(vec,train,seed):
    torch.set_num_threads(3);torch.manual_seed(seed);rg=np.random.default_rng(seed)
    net=Metric();ot=torch.optim.AdamW(net.parameters(),lr=.0014,weight_decay=.015)
    X=torch.tensor(vec);n=len(train)
    for epoch in range(14):
        net.train()
        if epoch in (8,12):
            for g in ot.param_groups:g['lr']*=.5
        for ix in np.array_split(rg.permutation(n),max(1,int(np.ceil(n/384)))):
            p=train[ix];x=X[torch.tensor(p,dtype=torch.long)]
            z=net.encode(x)
            similarities=(z[:,[0]]*z[:,1:]).sum(-1)
            hinge=F.softplus(14*(similarities[:,1:]-similarities[:,[0]]+.015)).mean()
            ot.zero_grad();hinge.backward();nn.utils.clip_grad_norm_(net.parameters(),2.0);ot.step()
    net.eval();torch.save(net.state_dict(),WORK/f'metric-{seed}.pt')
    with torch.no_grad():return torch.cat([net.encode(a) for a in torch.split(X,4096)]).numpy()


def summarize(scores,pp,group):
    out={}
    for k,idx in [('cosine_matched',1),('most_similar',2)]:
        v=scores[:,0]-scores[:,idx];u=np.unique(group[pp]);count=np.searchsorted(u,group[pp])
        correct=.5+.5*np.sign(v[pp]);acc=np.bincount(count,weights=correct)/np.bincount(count)
        out[k]={'triples':len(correct),'buyer_accuracy':float(acc.mean()),'triplet_accuracy':float(correct.mean()),'buyers':len(acc)}
    return out


def main():
    with np.load(WORK/'data.npz') as files:
        vec=files['vec'];tr=files['train'];te=files['test'];buyer=files['test_user'];cross=files['test_cross']
    scores={'cosine':(vec[te[:,[0]]]*vec[te[:,1:]]).sum(-1)}
    for seed in (42,666):
        h=fit_net(vec,tr,seed)
        scores[f'siamese_{seed}']=(h[te[:,[0]]]*h[te[:,1:]]).sum(-1);print('network',seed,flush=True)
    scores['siamese']=.5*(scores['siamese_42']+scores['siamese_666'])
    for n,full in [('tree_summary',False),('tree_full',True)]:
        scores[n]=tree(vec,tr,te,full);print(n,flush=True)
    res={}
    for name,s in scores.items():
        res[name]={k:summarize(s,mask,buyer) for k,mask in [('all',np.ones(len(te),bool)),('different_f2',cross),('same_f2',~cross)] if mask.any()}
    (HERE/'relation.json').write_text(json.dumps(res,indent=2)+'\n')
    np.savez(WORK/'held_relation.npz',**scores)
    print({k:(v['all']['cosine_matched']['buyer_accuracy'],v['all']['most_similar']['buyer_accuracy']) for k,v in res.items()},flush=True)

if __name__=='__main__':main()
