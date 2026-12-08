import json
from pathlib import Path
import numpy as np
import polars as pl
import lightgbm as lgb
from scipy.special import expit
from scipy.optimize import minimize
from ..assignment_competition.stage import WORK as MATCH
from ..witness_choice.stage import WORK as SOURCE
from ..witness_choice.learn import STATIC
from ..choice_expert.evaluate import components, FIT_END, TUNE_END, ranked_metrics
from ..organic_choices.evaluate import baselines
from ..cross_category_audience.evaluate import combine
from ..exact_covisits.recent.release import arrays,apply,HERE as COV
from ..all_shards_boost.evaluate import measure
from ..revisit_duels.evaluate import movement

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-paired-response-transfer')


def load(split):
    d=pl.read_parquet(SOURCE/split/'rows.parquet')
    a=np.load(MATCH/(split+'.npy'),mmap_mode='r')
    z=np.memmap(SOURCE/split/'lag.bin',mode='r',dtype='f4').reshape(-1,29)
    return d,a,z


def inputs(d,a,z,ix,full=False):
    if full:
        return np.column_stack((d.select(STATIC)[ix].to_numpy().astype('f4'),a[ix,:6],
                                np.log1p(np.maximum(0,z[ix]))))
    ranks=d.select(STATIC[7:])[ix].fill_null(.5).to_numpy().astype('f4')
    ranks=np.nan_to_num(ranks,nan=.5)
    hit=(z[ix,1]>0).astype('f4')
    # A short Bradley-Terry score learned separately from the full supervised student.
    return np.column_stack((ranks,ranks**2,hit,a[ix,0],a[ix,1],a[ix,2],
                            hit*ranks[:,-1],ranks[:,0]*ranks[:,-1],ranks[:,1]*ranks[:,4])).astype('f4')


def pairs(d,eligible,seed):
    f,i,y=[d[k].to_numpy() for k in ('feed_id','item_id','target')]
    st,n=components(f)
    rng=np.random.default_rng(seed)
    left=[];right=[];mass=[];lens=[]
    for s,g in zip(st[eligible[st]],n[eligible[st]]):
        ix=np.arange(s,s+g); pos=ix[(y[ix]>0)&(i[ix]>0)];neg=ix[(y[ix]==0)&(i[ix]>0)]
        for a in pos:
            options=neg[i[neg]!=i[a]]
            if len(options)==0: continue
            chosen=rng.choice(options,min(6,len(options)),replace=False)
            left.extend([a]*len(chosen));right.extend(chosen)
            mass.extend([1./(len(pos)*len(chosen))]*len(chosen));lens.extend([g]*len(chosen))
    return np.asarray(left),np.asarray(right),np.asarray(mass),np.asarray(lens)


def differences(d,a,z,paired):
    l,r=paired[:2]
    return inputs(d,a,z,l).astype(float)-inputs(d,a,z,r)


def bt(x,m,origin=None,reg=.003):
    m=m/m.sum()
    if origin is None: origin=np.zeros(x.shape[1])
    start=x@origin
    def obj(delta):
        logit=start+x@delta
        p=expit(-logit)
        return (float(m@np.logaddexp(0,-logit)+.5*reg*(delta@delta)),
                -(x.T@(m*p))+reg*delta)
    fit=minimize(obj,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'ftol':1e-12,'gtol':1e-8,'maxiter':100})
    assert fit.success
    return origin+fit.x


def judge(margin,weight):
    return dict(logloss=float(np.average(np.logaddexp(0.,-margin),weights=weight)),
                accuracy=float(np.average((margin>0)+.5*(margin==0),weights=weight)))


def permute(value,signature,group,rng):
    # Keep the whole distribution inside each stratum, including group sizes.
    idx=np.lexsort((rng.random(len(value)),signature,group))
    st=np.r_[0,np.flatnonzero((np.diff(signature[idx])!=0)|(np.diff(group[idx])!=0))+1]
    perm=np.roll(idx,-1);perm[np.r_[st[1:]-1,len(idx)-1]]=idx[st]
    v=value.copy();v[idx]=value[perm]
    return v


def learn(xx,y,w):
    spec=dict(objective='lambdarank',learning_rate=.065,num_leaves=31,lambda_l2=12,
              min_data_in_leaf=130,max_bin=85,verbosity=-1,force_col_wise=True,num_threads=4,
              seed=83131,label_gain=[0,1],lambdarank_norm=False)
    pool=lgb.Dataset(xx,label=y,weight=np.repeat(w/w.mean(),2),group=np.full(len(w),2,'i4'),categorical_feature=[0])
    return lgb.train(spec,pool,num_boost_round=150)


def main():
    WORK.mkdir(exist_ok=True)
    src,a,z=load('production'); val,va,vz=load('val')
    gold,ok,_,archive,_=baselines()
    keys=['feed_id','item_id','target']
    assert val.select(keys).cast(gold.select(keys).schema).equals(gold.select(keys))
    f,i,t,u,y=[gold[k].to_numpy() for k in ('feed_id','item_id','timestamp','user_id','target')]
    g,_=components(f)
    tc=np.sort(t[g][ok[g]])[np.count_nonzero(ok[g])*2//3]
    calib=ok&(t>=tc)
    adapt=ok&(t<tc)&~np.isin(u,u[calib&(u>0)])
    stime=src['timestamp'].to_numpy(); ss,_=components(src['feed_id'].to_numpy())
    t1,t2=np.sort(stime[ss])[[len(ss)//3,len(ss)*5//6]]
    source=pairs(src,stime<t1,63341); student=pairs(src,(stime>=t1)&(stime<t2),71112)
    target=pairs(val,adapt,92311); hold=pairs(val,calib,719993)
    src_coef=bt(differences(src,a,z,source),source[2])
    target_coef=bt(differences(val,va,vz,target),target[2],src_coef,reg=.005)
    xx=differences(val,va,vz,hold)
    checks={name:judge(xx@coef,hold[2]) for name,coef in [('ordinary',src_coef),('randomized',target_coef)]}
    l,r,m,n=student
    xx=differences(src,a,z,student)
    ps=expit(xx@src_coef);pt=expit(xx@target_coef)
    weights=(pt/ps).clip(.25,4)
    sham=permute(weights,np.minimum((ps*20).astype('i4'),19),np.searchsorted([23,50,119],n),np.random.default_rng(703991))
    audit=dict(ordinary_pairs=len(source[0]),student_pairs=len(l),target_pairs=len(target[0]),hold_pairs=len(hold[0]),
               target_feeds=int(np.unique(f[adapt]).size),calibration_feeds=int(np.unique(f[calib]).size),
               student_feeds=int(src['feed_id'][l].n_unique()),held=checks,
               ratio_quantiles=np.quantile(weights,[0,.1,.5,.9,.99,1]).tolist(),
               upweighted_pair_fraction=float((weights>1).mean()),
               weighted_ess=float((m@weights)**2/(np.sum((m*weights)**2))*(np.sum(m**2)/(m.sum()**2))),
               src=src_coef.tolist(),randomized=target_coef.tolist())
    print(audit['held'],audit['ratio_quantiles'],flush=True)
    (HERE/'sources.json').write_text(json.dumps(audit,indent=2)+'\n')
    trainrows=np.column_stack((l,r)).ravel()
    matrix=inputs(src,a,z,trainrows,full=True)
    vmat=inputs(val,va,vz,np.arange(len(val)),full=True)
    label=np.tile([1.,0.],len(l))
    preds={}
    for name,w in [('ordinary',np.ones(len(l))),('weighted',weights),('shuffled',sham)]:
        model=learn(matrix,label,m*w)
        model.save_model(str(WORK/(name+'.txt')))
        preds[name]=model.predict(vmat,num_threads=4).astype('f4')
        print('trained',name,flush=True)
    preds['odds_shift']=inputs(val,va,vz,np.arange(len(val)))@(target_coef-src_coef)
    np.savez(WORK/'scores.npz',**preds)
    k,old,new=arrays('val')
    assert k.cast(gold.select(keys[:2]).schema).equals(gold.select(keys[:2]))
    base=apply(archive['choice_release'],old,new,f,json.loads((COV/'submission.json').read_text())['calibration'])
    weighted=preds['weighted']-preds['ordinary']; shuffled=preds['shuffled']-preds['ordinary']
    arms={k:[v] for k,v in preds.items()}
    arms.update(ordinary_and_shift=[preds['ordinary'],preds['odds_shift']],
                ordinary_and_weighted=[preds['ordinary'],weighted],ordinary_and_shuffled=[preds['ordinary'],shuffled])
    sc={};co={}
    for name,v in arms.items(): sc[name],co[name]=combine(base.astype(float),v,y,calib,f)
    waves=measure(gold,base,sc)
    for w,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        row=waves[w]
        row['native']={k:float(ranked_metrics(v[mask],f[mask],i[mask],y[mask])[0].mean()) for k,v in preds.items()}
        row['conditional']= {k:judge(differences(val,va,vz,P)@c,P[2]) for P in [pairs(val,mask,91939)]
                            for k,c in [('source',src_coef),('target',target_coef)]}
        row['weighted_vs']={k:movement(sc['weighted'],v,f,i,y,mask) for k,v in
                            [('best',base),('ordinary',sc['ordinary']),('shuffled',sc['shuffled'])]}
        print(w,row['native'],{k:round(v['delta'],7) for k,v in row['scores'].items()},flush=True)
    (HERE/'results.json').write_text(json.dumps(dict(waves=waves,weights=co),indent=2)+'\n')


if __name__=='__main__':
    main()
