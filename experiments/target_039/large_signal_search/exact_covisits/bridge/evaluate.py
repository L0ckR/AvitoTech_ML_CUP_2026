"""Evaluate a frozen third witness. Bound both arbitrary promotions and any common binary bonus."""
import json
import numpy as np
import polars as pl

from .data import WORK,HERE
from ..recent.data import WORK as RECENT_WORK,HERE as RECENT
from ..recent.release import apply
from ..recent.evaluate import arrays
from ..release.features import KEY,ID
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import FIT_END,TUNE_END,BINS,components,ranked_metrics,official_scorer,transfer


def strict_oracle(yy,ff,ii,base,novel):
    # Maximize over all arbitrary score changes restricted to the novel set. Sorting permitted positives first
    # and permitted negatives last dominates any reordering at each binary DCG cutoff.
    high=base.copy();high[novel&(yy>0)]=10000.
    unrestricted=high.copy();unrestricted[novel&(yy==0)]=-10000.
    return {k:ranked_metrics(s,ff,ii,yy)[0] for k,s in [('arbitrary_promotions',high),('unrestricted',unrestricted)]}


def bonus_ceiling(y,f,item,base,gate):
    # Exact continuous crossing sweep for one shared positive scalar. On a tie the official metric is
    # pessimistic, so each attainable maximizer is represented by an open interval (and b=0).
    st,n=components(f);disc=1./np.log2(np.arange(n.max())+2.)
    discounts=disc[np.arange(len(f))-np.repeat(st,n)]
    ideal=np.r_[0.,np.cumsum(disc)][np.add.reduceat(y,st).astype(int)]
    def ordered(order):
        return float((np.add.reduceat(y[order]*discounts,st)/ideal).mean())
    baseline=ordered(np.lexsort((item,y,-base,f)))
    prior=ordered(np.lexsort((item,y,-base,gate,f)))
    gaps=[];changes=[]
    for lo,k in zip(st,n):
        sl=slice(lo,lo+k);b=base[sl].astype(float);lab=y[sl].astype(int);seen=gate[sl]
        if not seen.any() or seen.all():continue
        pos=np.flatnonzero(seen);neg=np.flatnonzero(~seen)
        # Stable within-family ranking, including the required handling of ties.
        pos=pos[np.lexsort((item[sl][pos],lab[pos],-b[pos]))];neg=neg[np.lexsort((item[sl][neg],lab[neg],-b[neg]))]
        def push(a,c):
            if not len(a) or not len(c):return
            outer_rank=a[:,None]+c[None,:]
            delta=(lab[pos[a]][:,None]-lab[neg[c]][None,:])*(disc[outer_rank]-disc[outer_rank+1])
            normal=disc[:lab.sum()].sum()*len(st)
            gaps.append((b[neg[c]][None,:]-b[pos[a]][:,None]).ravel());changes.append((delta/normal).ravel())
        push(np.flatnonzero(lab[pos]>0),np.flatnonzero(lab[neg]==0))
        push(np.flatnonzero(lab[pos]==0),np.flatnonzero(lab[neg]>0))
    if not gaps:return {'delta':0.,'bonus':0.,'gain_at_extreme_promotion':0.}
    g=np.concatenate(gaps);c=np.concatenate(changes);o=np.argsort(g,kind='stable');g=g[o];c=c[o]
    group=np.r_[0,np.flatnonzero(np.diff(g))+1]
    steps=g[group]
    score=prior+np.cumsum(np.add.reduceat(c,group))
    best=baseline;bonus=0.;idx=np.flatnonzero(steps>=0.)
    # If many negative gaps already switched, b infinitesimally > 0 also can appear before the first positive gap.
    right=np.searchsorted(steps,0.,side='right')-1
    if right>=0 and score[right]>best:
        best=score[right]
        bonus=float(.5*steps[right+1]) if right+1<len(steps) else 1.
    if len(idx):
        selected=idx[np.argmax(score[idx])]
        if score[selected]>best:
            best=float(score[selected])
            b=steps[selected]
            next_threshold=steps[selected+1] if selected+1<len(steps) else b+1
            bonus=float(.5*(b+next_threshold))
    np.testing.assert_allclose(ordered(np.lexsort((item,y,-base,~gate,f))),score[-1],atol=2e-12,rtol=0)
    verify=np.lexsort((item,y,-(base.astype(float)+bonus*gate),f))
    np.testing.assert_allclose(ordered(verify),best,atol=2e-12,rtol=0)
    return {'delta':float(best-baseline),'bonus':bonus,'gain_at_extreme_promotion':float(score[-1]-baseline)}


def evaluate_wave(f,item,y,uid,b,active,control,old,new,recent_bonus,bins,judge):
    starts,sizes=components(f)
    mask=active&~(old|new);fake=control&~(old|new)
    def score(h):
        m=h.astype(float)-np.repeat(np.add.reduceat(h.astype(float),starts)/sizes,sizes)
        return (b.astype(float)+recent_bonus*m).astype('f4')
    signals={'two_banks':b,'new_only':score(mask),'new_history_control':score(fake),'all_new_bank':score(active)}
    nd={};r={}
    for name,s in signals.items():
        nd[name],_=ranked_metrics(s,f,item,y)
        check=judge(pl.DataFrame({'feed_id':f,'target':y,'score':s}))
        np.testing.assert_allclose(nd[name].mean(),check['ndcg'],atol=1e-12,rtol=0)
        order=np.lexsort((item,y,-s,f));rank=np.empty(len(f),'i4')
        rank[order]=np.arange(len(f))-np.repeat(starts,sizes)+1;r[name]=rank
    known=uid[starts]>0
    def compare(k,ref):
        z=nd[k]-nd[ref];p=r[k];q=r[ref]
        def boundary(depth):
            enter=(p<=depth)&(q>depth);exit=(p>depth)&(q<=depth)
            return {'entries':int(enter.sum()),'positive_in':int(y[enter].sum()),'positive_out':int(y[exit].sum())}
        return {'delta_ndcg':float(z.mean()),'delta_public':transfer(z,sizes,bins),'known_buyer_delta':float(z[known].mean()),
                'helped':int((z>1e-12).sum()),'harmed':int((z< -1e-12).sum()),'top1':boundary(1),'top10':boundary(10)}
    ceiling={k:float((v-nd['two_banks']).mean()) for k,v in strict_oracle(y,f,item,b,mask).items()}
    coarse=bonus_ceiling(y,f,item,b,mask)
    assert coarse['delta']<=ceiling['unrestricted']+1e-6
    def coverage(a):
        return {'candidates':int(a.sum()),'positives':int(y[a].sum()),'feeds':int(np.maximum.reduceat(a,starts).sum()),
                'feeds_with_positive':int(np.maximum.reduceat(a&(y>0),starts).sum()),
                'positive_rank31plus':int((a&(y>0)&(r['two_banks']>30)).sum())}
    return {'feeds':len(starts),'rows':len(y),'ndcg':{k:float(v.mean()) for k,v in nd.items()},
            'coverage':{k:coverage(a) for k,a in [('all',active),('new',mask),('new_control',fake)]},
            'deltas':{k:compare(k,'two_banks') for k in signals if k!='two_banks'},
            'personal_minus_control':compare('new_only','new_history_control'),'strict_label_informed_bound':ceiling,
            'posthoc_maximum_single_common_bonus':coarse}


def main():
    raw,_,_,base,_=baselines()
    f,ii,y,t,uid=(raw[k].to_numpy() for k in (KEY,ID,'target','timestamp','user_id'))
    keys,old,new=arrays('val');assert keys.cast(raw.select(KEY,ID).schema).equals(raw.select(KEY,ID))
    lags=[np.fromfile(RECENT_WORK/('lag-'+s)/'flags.bin',dtype='u1').reshape(-1,2)[:,0].astype(bool) for s in ('old','recent')]
    weight=json.loads((RECENT/'results.json').read_text())['weights']['two_weights']
    scale=float(weight['coef'][2]/weight['scale'][1])
    bits={k:np.load(WORK/k/'flags.npy') for k in ('standin','expanding')}
    bins=json.loads(BINS.read_text())['bins'];judge=official_scorer()
    result={'old_recent_fixed_logit_bonus':scale,'source_weights':weight,'evaluations':{}}
    for channel,bank,k in [('published_prior_val_above_current',(old,new),'expanding'),('train_standin_above_time_shift',lags,'standin'),
                            ('published_prior_val_above_time_shift',lags,'expanding')]:
        b=apply(base['choice_release'],*bank,f,weight)
        res={}
        for name,ok in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
            ref=b[ok]
            if channel.endswith('current'):
                expected=json.loads((RECENT/'results.json').read_text())['waves'][name]['versus_base']['two_weights']['ndcg']
                np.testing.assert_allclose(ranked_metrics(ref,f[ok],ii[ok],y[ok])[0].mean(),expected,atol=1e-12,rtol=0)
            res[name]=evaluate_wave(f[ok],ii[ok],y[ok],uid[ok],ref,bits[k][ok,0]>0,bits[k][ok,1]>0,
                                    bank[0][ok],bank[1][ok],scale,bins,judge)
        result['evaluations'][channel]=res
        print(channel,{w:(v['coverage']['new'],v['deltas']['new_only']['delta_ndcg'],v['strict_label_informed_bound'],v['posthoc_maximum_single_common_bonus']) for w,v in res.items()},flush=True)
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
