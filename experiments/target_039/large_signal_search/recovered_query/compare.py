"""Fit conditional choice within the actual previous slate using first subsequent action."""
import json
import numpy as np
import polars as pl
import torch
from torch.nn import functional as F
from .prepare import HERE,WORK
from .model import ARMS,get_features,lookup,arrays
from ..market.graph import ROSTER,RAW_TRAIN,RAW_VAL,embeddings
from ..personal_matrix.evaluate import BASE
from ...learner.fit import FIT_END,TUNE_END
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg
from ...position_permutation.refit.evaluate import official_scorer
from scipy.optimize import minimize

torch.set_num_threads(2)
K=16
# Reserve all buyers in fold 0 after day 20708 for the production comparison.
END=20707*86400


def source():
    df=pl.read_parquet(WORK/'production.parquet')
    raw=pl.scan_parquet(list(json.loads(ROSTER.read_text()).values())).filter(pl.col('feed_id').is_in(df['feed_id'].implode())).select('feed_id','item_id','target','pos').collect()
    data=df.join(raw,on='feed_id',validate='1:1').sort('feed_id')
    matrix=embeddings(RAW_TRAIN); rows=[];Y=[];Xs=[[],[],[]]; h=[];hpos=[]
    for r in data.iter_rows(named=True):
        items=np.asarray(r['item_id']); positive=np.flatnonzero(items==r['future_item'])
        if len(positive)!=1: continue
        k=positive[0];codes=np.asarray(r['item_id__embedding_idx']);cat=np.asarray(r['category_id'])
        label=np.asarray(r['target'])
        neg=np.flatnonzero((items!=r['future_item']) & (codes>=0) & (label==0))
        if not len(neg) or codes[k]<0: continue
        q,hist,c,own,shuf=get_features(r,matrix)
        rng=np.random.default_rng(r['feed_id']+718)
        # Prefer legitimate same-category alternatives in the original slate, then use additional exposed negatives.
        intra=rng.permutation(neg[cat[neg]==cat[k]])
        all_neg=rng.permutation(np.setdiff1d(neg,intra))
        pick=np.r_[k,intra[:10],rng.permutation(np.r_[intra[10:],all_neg])[:K-min(10,len(intra))]].astype(int)
        choices=np.zeros((K+1,128),np.float32);choices[:len(pick)]=q[pick]
        rows.append((r['feed_id'],r['user_id'],r['timestamp'],r['future_timestamp'],len(pick),int(label[k]),int(r['pos'][k]),len(intra)))
        Y.append(choices)
        for x,a in zip(Xs,(c,own,shuf)):x.append(a)
    rows=np.asarray(rows); Y=np.stack(Y)
    X=arrays(*[np.stack(x) for x in Xs])
    return rows,Y,X


def learn(x,Y,ns,mask):
    g=np.random.default_rng(114)
    xt=torch.from_numpy(x); yt=torch.from_numpy(Y); size=torch.from_numpy(ns)
    grid=torch.arange(K+1)
    w=torch.zeros((x.shape[1],128),requires_grad=True)
    opt=torch.optim.AdamW([w],lr=.0012,weight_decay=.025)
    indices=np.flatnonzero(mask)
    for epoch in range(6):
        for ii in np.array_split(g.permutation(indices),int(np.ceil(len(indices)/256))):
            s=torch.einsum('bd,bkd->bk',xt[ii]@w,yt[ii]); s=s.masked_fill(grid>=size[ii,None],-1000)
            loss=-F.log_softmax(s,dim=1)[:,0].mean()+.01*w.square().sum()/128
            opt.zero_grad();loss.backward();opt.step()
    return w.detach().numpy()


def ranking(rows,Y,X):
    fs,users,t,tt,sizes,label,position,samecats=rows.T
    hsh=pl.Series(users).hash(seed=9741).to_numpy()%4
    train=(hsh!=0)&(tt<END)
    test=(hsh==0)&(t>END+86400)
    models={};stat={}
    for name,xx in zip(ARMS,X):
        w=learn(xx,Y,sizes,train)
        s=np.einsum('bd,bkd->bk',xx[test]@w,Y[test]);available=(np.arange(K+1)<sizes[test,None]);s[~available]=-1e6
        rank=(s[:,1:]>s[:,[0]]).sum(axis=1)+1
        stat[name]={'chosen_first':float((rank==1).mean()),'mean_reciprocal_rank':float(np.mean(1/rank)),
                    'pair_accuracy':float(np.mean((sizes[test]-rank)/(sizes[test]-1)))}
        models[name]=learn(xx,Y,sizes,np.ones(len(sizes),bool))
    desc={'all_examples':len(Y),'first_action_labeled_positive':float(label.mean()),'signals_with_same_category_rival':float((samecats>0).mean()),
          'old_fit':int(train.sum()),'held':int(test.sum()),'held_distinct_buyers':int(len(np.unique(users[test]))),'models':stat}
    return models,desc


def offsets(x):
    return np.r_[0,1+np.flatnonzero(np.diff(x)),len(x)]


def weight(a,s,y,f):
    off=offsets(f); lengths=np.diff(off)
    positive=y/np.repeat(np.add.reduceat(y,off[:-1]),lengths)
    z=np.column_stack((a,s)); z[:,1]=s
    def fun(b):
        v=z@b
        exp=np.exp(v-np.repeat(np.maximum.reduceat(v,off[:-1]),lengths))
        p=exp/np.repeat(np.add.reduceat(exp,off[:-1]),lengths)
        return -positive@np.log(p.clip(1e-18))/len(lengths)+.002*b[1]**2, z.T@(p-positive)/len(lengths)+np.array([0,.004*b[1]])
    res=minimize(fun,[.5,.1],jac=True,method='L-BFGS-B',bounds=[(.01,5.),(-5.,5.)]); assert res.success
    return res.x


def evaluate(models):
    val=pl.scan_parquet(str(RAW_VAL/'impressions/*.parquet')).select('feed_id','item_id','item_id__embedding_idx','category_id','f1','f2',
      'user_embedding','history__item_id__embedding_idx').sort('feed_id').collect()
    raw=embeddings(RAW_VAL)
    with np.load(BASE) as archive:
        feed,item,y,t,fit,base,size=[archive[k] for k in ('feed','item','y','t','fit','ranks','size')]
    vals={k:[] for k in ARMS};cursor=0
    for row in val.iter_rows(named=True):
        q,_,c,a,s=get_features(row,raw);order=np.argsort(row['item_id'])
        assert np.array_equal(np.asarray(row['item_id'])[order],item[cursor:cursor+len(q)]);cursor+=len(q)
        for k,vec in zip(ARMS,(c,np.r_[c,a],np.r_[c,s])):
            vals[k].append(q[order]@(vec@models[k]))
    frac=(base-.5)/size
    anchor=np.log(frac/(1-frac))
    arm={'incumbent':base};weights={}
    for name,x in vals.items():
        z=np.concatenate(x).astype(float)
        z/=max(float(z[fit].std()),1e-5)
        b=weight(anchor[fit],z[fit],y[fit],feed[fit]);weights[name]=b.tolist()
        arm['standalone_'+name]=ordinal(feed,item,z)
        arm[name]=ordinal(feed,item,b[0]*anchor+b[1]*z)
        # Independent check with aggressive fixed 1:1 rank blend, no tuning on the two holdouts.
        r=arm['standalone_'+name]
        arm['equal_'+name]=ordinal(feed,item,base+r)
    official=official_scorer();out={}
    for wave,used in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        means={}
        frame=pl.DataFrame({'feed_id':feed[used],'target':y[used]})
        for k,vs in arm.items():
            ids,v=per_feed_ndcg(feed[used],y[used],vs[used]);scr=official(frame.with_columns(pl.Series('score',vs[used])))
            np.testing.assert_allclose(scr['ndcg'],v.mean(),rtol=0,atol=1e-12);means[k]=float(v.mean())
        out[wave]=dict(ndcg=means,real_minus_base=means['real']-means['incumbent'],real_minus_shuffled=means['real']-means['shuffled'],
                       top_changes=int(((arm['real'][used]==size[used])&(base[used]!=size[used])).sum()),
                       fixed_equal_real_minus_base=means['equal_real']-means['incumbent'],fixed_equal_real_minus_placebo=means['equal_real']-means['equal_shuffled'])
    return dict(weights=weights,slates=out)


if __name__=='__main__':
    r,Y,X=source()
    models,desc=ranking(r,Y,X)
    print(desc,flush=True)
    np.savez(WORK/'contrastive.npz',**models)
    result={'actual_actions':desc,'ranking':evaluate(models)}
    (HERE/'contrastive.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['ranking'],flush=True)
