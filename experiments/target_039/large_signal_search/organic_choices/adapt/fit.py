"""Calibrate frozen organic similarities on actual production choice sets and evaluate on full randomized feeds."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.optimize import minimize

from ..evaluate import baselines,KEYS
from ...choice_expert.evaluate import components, ranked_metrics
from ...equality_groups.choice.run import position_margin
from experiments.neural_fulltrain_20261117.compare import ordinal,per_feed_ndcg
from experiments.target_039.position_permutation.refit.evaluate import official_scorer
from experiments.target_039.learner.fit import FIT_END,TUNE_END

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-organic-supervised-adaptation')
CHOICE=Path('/tmp/avito-choice-expert')
CUT=1789689600
ARMS={'raw':0,'real':1,'shuffled':2}


def group_center(v,st,n):
    return v-np.repeat(np.add.reduceat(v,st,axis=0)/n.reshape((-1,)+(1,)*(v.ndim-1)),n,axis=0)


def load(split):
    with np.load(WORK/f'{split}_scores.npz') as p: scores,known,sel=[p[k] for k in ['scores','donor_exists','evaluated_feed_indices']]
    with np.load(CHOICE/f'{split}.npz') as p:
        d={k:p[k] for k in ['feed','uid','timestamp','hcat','htype','cat','raw','target']}
        if split=='val':
            n=np.diff(p['offset']); d['item']=p['item']
            idx=np.arange(len(n)); owner=np.repeat(idx,n)
        else:
            idx=sel;mask=p['mask'][idx];owner=np.repeat(idx,mask.sum(1));n=mask.sum(1)
            scores=scores[idx][mask]
            d['end']=p['maxpos'][owner].astype(int);d['slot']=p['slot'][idx][mask].astype(int)
            for k in ['cat','raw','target']:d[k]=d[k][idx][mask]
    f=d['feed'][owner];assert np.all(np.diff(f)>=0)
    st=np.r_[0,np.cumsum(n,dtype=np.int64)[:-1]]
    nc=(d['hcat'][:,:16]>=0).sum(1)
    # Compute candidate-dependent support without allocating all pairwise item embeddings.
    recent=np.empty((len(owner),3),np.float32)
    for a in range(0,len(owner),32000):
        s=slice(a,a+32000);z=owner[s]
        same=d['hcat'][z,:16]==d['cat'][s,None]
        recent[s,0]=same[:,:4].any(1)
        recent[s,1]=same.any(1)
        recent[s,2]=same.sum(1)/nc[z].clip(1)
    freshtype=d['htype'][owner,0]; hist_n=nc[owner]
    d2=d['raw'].astype(np.float32)
    common=np.column_stack((d2,np.maximum(d2-.5,0),d2[:,1]==0,recent))
    delta=scores[:,:,0]-scores[:,:,1]
    delta[~known[owner]]=0
    self_score=group_center(scores[:,:,0],st,n).astype(np.float32)
    pair_score=group_center(delta,st,n).astype(np.float32)
    strength=np.sqrt(np.add.reduceat(self_score[:,0]**2,st)/n)
    return dict(common=common.astype(np.float32),f=f,y=d['target'],t=d['timestamp'][owner],s=self_score,p=pair_score,
            n=n,st=st,owner=owner,match=recent[:,0],n_hist=hist_n,freshtype=freshtype,
            strength=np.repeat(strength,n).astype(np.float32),have_donor=known[owner],item=d.get('item'),
            **{k:d[k] for k in ['end','slot'] if k in d})


def matrix(d,arm,scales):
    if arm=='common':return d['common']
    j=ARMS[arm];s=d['s'][:,j]/scales[0];p=d['p'][:,j]/scales[1]
    peak=(d['strength']/scales[0]).clip(0,3)
    gates=(d['match'],d['n_hist']>=8,peak)
    return np.column_stack((d['common'],s,p,*(s*g for g in gates),*(p*g for g in gates),
                            *(p*(d['freshtype']==k) for k in range(1,10)))).astype(np.float32)


def learn(x,y,feed,offset):
    st,n=components(feed)
    assert int(y.sum())==len(st)
    x=np.ascontiguousarray(x,dtype=np.float32)
    off=offset.astype(np.float32);y=y.astype(np.float32)
    # Use a diagonal change of optimizer coordinates; the objective and its ridge penalty retain
    # exactly the original common raw-cosine units for all heads.
    pre=np.sqrt(np.einsum('ij,ij->j',x,x,dtype=np.float64)/len(x)+.004)
    def loss(u):
        w=u/pre
        v=x@w.astype(np.float32)+off
        rowmax=np.repeat(np.maximum.reduceat(v,st),n)
        ex=np.exp(v-rowmax)
        prob=ex/np.repeat(np.add.reduceat(ex,st),n)
        value=-np.log(np.maximum(prob[y==1],1e-35)).mean(dtype=np.float64)+.002*(w@w)
        grad=(x.T@(prob-y))/len(st)+.004*w
        return value,grad.astype(float)/pre
    res=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':400,'ftol':5e-8,'gtol':2e-5,'maxls':50})
    assert res.success,res.message
    return res.x/pre,{'iterations':res.nit,'penalized_loss':res.fun,'max_gradient':float(np.abs(res.jac*pre).max())}


def train():
    d=load('train');fit=d['t']<CUT; feed=d['f'][fit]
    assert np.unique(feed).size==667555
    scales=[d['s'][fit,0].std(dtype=np.float64).clip(.03),d['p'][fit,0].std(dtype=np.float64).clip(.03)]
    offset=position_margin(d['slot'],d['end'],d['end']+1,fit,d['y'])
    out={}; report={'fit_feeds':len(np.unique(feed)),'fit_rows':int(fit.sum()),'held_production_feeds':len(np.unique(d['f'][~fit])),
             'common_scales_from_raw_cosine':np.asarray(scales).tolist(),'heads':{}}
    vals={}
    for arm in ['common',*ARMS]:
        x=matrix(d,arm,scales);xf=x[fit]
        # Common raw channels have identical units/statistics in all arms. The standardized score and
        # interaction terms already use the same precomputed raw-cosine denominator in all arms.
        mean=np.zeros(xf.shape[1],np.float32);sd=np.ones_like(mean);k=d['common'].shape[1]
        mean[:k]=xf[:,:k].mean(0,dtype=np.float64);sd[:k]=xf[:,:k].std(0,dtype=np.float64).clip(.1)
        xf-=mean;xf/=sd
        model,tracking=learn(xf,d['y'][fit],feed,offset[fit]);del xf
        w=(model/sd).astype(np.float32)
        vals[arm]=(x[~fit]-mean)@w
        out[arm]={'mean':mean.tolist(),'weight':w.tolist()}
        g=vals[arm]+offset[~fit];st,n=components(d['f'][~fit]);m=d['y'][~fit].astype(bool)
        exp=np.exp(g-np.repeat(np.maximum.reduceat(g,st),n));p=exp/np.repeat(np.add.reduceat(exp,st),n)
        tracking['direct_production_held_NLL_with_common_exposure']=float(-np.log(p[m]).mean())
        tracking['direct_production_held_NDCG']=float(per_feed_ndcg(d['f'][~fit],m.astype(np.int8),vals[arm])[1].mean())
        report['heads'][arm]=tracking;print('Production fit',arm,tracking,flush=True)
    (WORK/'heads.json').write_text(json.dumps({'scales':np.asarray(scales).tolist(),'arms':out})+'\n')
    (HERE/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    return {'scales':scales,'arms':out}


def stack(anchor,raw,shared_scale,feed,y,fit):
    x=np.column_stack((anchor,raw/shared_scale))
    st,n=components(feed[fit]);yf=y[fit].astype(float);yf/=np.repeat(np.add.reduceat(yf,st),n)
    xf=x[fit]
    def loss(w):
        score=xf@w
        ex=np.exp(score-np.repeat(np.maximum.reduceat(score,st),n))
        prob=ex/np.repeat(np.add.reduceat(ex,st),n)
        return -yf@np.log(prob.clip(1e-100))/len(st)+.005*w[1]**2,xf.T@(prob-yf)/len(st)+[0,.01*w[1]]
    r=minimize(loss,[1.,0.],jac=True,method='L-BFGS-B',bounds=[(.05,8),(-8,8)]);assert r.success
    return x@r.x,r.x.tolist()


def evaluate(heads):
    raw,fit,_,prev,receipt=baselines(); d=load('val')
    f,i,y,t=(raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp'])
    assert np.array_equal(y,d['y']) and np.array_equal(f,d['f']) and np.array_equal(i,d['item'])
    st,n=components(f); pred={'release':prev['choice_release'],'public_predecessor':prev['public_predecessor']}
    for arm,model in heads['arms'].items():
        x=matrix(d,arm,heads['scales'])
        pred['direct_'+arm]=(x-np.array(model['mean'],dtype=np.float32))@np.array(model['weight'],dtype=np.float32)
    diff={arm:group_center(pred['direct_'+arm]-pred['direct_common'],st,n) for arm in ARMS}
    diff['real_minus_shuffled']=diff['real']-diff['shuffled']
    scale=diff['raw'][fit].std(dtype=float).clip(.03)
    weights={}
    for k,rr in diff.items():
        pred['stack_'+k],weights[k]=stack(prev['choice_release'].astype(float),rr,scale,f,y,fit)
    out={'shared_randomized_OOF_scale':float(scale),'weights':weights,'fit_feeds':int(np.unique(f[fit]).size),
         'train_covariates':str(HERE/'protocol.md'),'evaluation':'official scorer on original float32 raw logits, negative-first ties; both archived bases verified by wave'}
    judge=official_scorer()
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff=f[mask]; st,n=components(ff);size=np.repeat(n,n);frame=raw.filter(mask).select('feed_id','target')
        vals={};top={};meta={}
        for arm,s in pred.items():
            score=np.asarray(s[mask],dtype=np.float32)
            v,first=ranked_metrics(score,ff,i[mask],y[mask]);vals[arm]=v
            top[arm]=y[mask][first]
            off=judge(frame.with_columns(pl.Series('score',score,dtype=pl.Float32)))
            np.testing.assert_allclose(off['ndcg'],v.mean(),atol=1e-12,rtol=0)
            assert off['groups']==len(st) and off['independent_numpy_check']=='passed'
            meta[arm]={'full_NDCG':float(v.mean()),'positive_first':int(top[arm].sum()),
                       'tied_rows':len(ff)-pl.DataFrame({'feed':ff,'score':score}).n_unique()}
        for arm,archived in [('release','add_personal_vs_intrinsic'),('public_predecessor','incumbent')]:
            official_base=receipt['waves'][wave]['metrics'][archived]
            np.testing.assert_allclose(meta[arm]['full_NDCG'],official_base['ndcg'],rtol=0,atol=1e-12)
            assert meta[arm]['positive_first']==official_base['top1_positives']
        pairs=[('direct_real','direct_raw'),('direct_real','direct_shuffled'),('direct_real','release'),
               ('stack_real','release'),('stack_real','stack_raw'),('stack_real','stack_shuffled'),('stack_real_minus_shuffled','release')]
        out[wave]={'feeds':len(st),'scores':meta,'comparisons':{}}
        for left,right in pairs:
            diff=vals[left]-vals[right]
            top_l=top[left];top_r=top[right]
            out[wave]['comparisons'][left+'_minus_'+right]={'delta':float(diff.mean()),'feeds_better':int((diff>1e-12).sum()),
                'feeds_worse':int((diff< -1e-12).sum()),'first_fixed':int(((top_l==1)&(top_r==0)).sum()),
                'first_spoiled':int(((top_l==0)&(top_r==1)).sum())}
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')
    print({w:out[w]['comparisons'] for w in ['early','late']},flush=True)


if __name__=='__main__':
    path=WORK/'heads.json'
    model=json.loads(path.read_text()) if path.exists() else train()
    evaluate(model)
