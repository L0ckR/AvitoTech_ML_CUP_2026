"""Learn whether an entire competing order helps, using earlier per-slate NDCG rewards."""
import json
import numpy as np
import lightgbm as lgb
from .stage import HERE, WORK
from ..organic_choices.evaluate import baselines
from ..exact_covisits.recent.release import apply, arrays, HERE as COV
from ..choice_expert.evaluate import components, ranked_metrics, FIT_END, TUNE_END
from ..revisit_duels.evaluate import movement


def inputs(start,n,base,alt,ids,witness,x):
    slate=[]
    for s, nn in zip(start,n):
        sl=slice(s,s+nn)
        a=base[sl].astype(float); b=alt[sl].astype(float)
        i=ids[sl];e=witness[sl]; local=x[sl]
        aa=np.lexsort((i,-a));bb=np.lexsort((i,-b))
        inv_a=np.argsort(aa);inv_b=np.argsort(bb)
        k=min(10,nn)
        topa,topb=aa[0],bb[0]
        phi=[np.log1p(nn),e.mean(),e[aa[:k]].mean(),e[bb[:k]].mean(),
             np.mean((inv_a<k)&(inv_b<k))*nn/k,(inv_a[topb]+1)/nn,(inv_b[topa]+1)/nn,
             (np.abs(inv_a-inv_b)).mean()/nn]
        for score,order in [(a,aa),(b,bb)]:
            phi.extend([score.std(),score[order[0]]-score[order[1]],score[order[0]]-score[order[k-1]]])
        # Conditions under which an alternative might cover a distinctive past interest.
        for col in [0,2,4,5]:
            value=local[:,col]
            phi.extend([value.mean(),value.std(),value[topa],value[topb]])
        slate.append(phi)
    return np.array(slate)


def main():
    d,fit,_,archive,_=baselines()
    f,i,y,t,u=[d[k].to_numpy() for k in ('feed_id','item_id','target','timestamp','user_id')]
    keys,old,new=arrays('val')
    assert keys.cast(d.select('feed_id','item_id').schema).equals(d.select('feed_id','item_id'))
    base=apply(archive['choice_release'],old,new,f,json.loads((COV/'submission.json').read_text())['calibration'])
    a,n=components(f)
    fit=fit[a]; cut=np.sort(t[a][fit])[fit.sum()*2//3]
    interim=fit&(t[a]<cut)
    validate=fit&~interim
    overlaps=np.unique(u[a][validate & (u[a]>0)])
    interim &= ~np.isin(u[a],overlaps)
    x=np.load(WORK/'val.npy',mmap_mode='r')
    alt=np.load(WORK/'predictions.npz')['assigned']
    phi=inputs(a,n,base,alt,i,old|new,x)
    reward=ranked_metrics(alt,f,i,y)[0]-ranked_metrics(base,f,i,y)[0]
    def model(mask,shuffled):
        label=reward[mask].copy()
        if shuffled:
            rng=np.random.default_rng(991)
            buckets=np.searchsorted([30,50,80,120,180],n[mask])
            for b in np.unique(buckets):
                j=np.flatnonzero(buckets==b)
                label[j]=rng.permutation(label[j])
        reg=lgb.train(dict(objective='regression',num_leaves=7,min_data_in_leaf=160,
               learning_rate=.045,lambda_l2=15,seed=123,num_threads=3,verbosity=-1),
               lgb.Dataset(phi[mask],label),num_boost_round=80)
        return reg.predict(phi,num_threads=3)
    def check(pred,sel):
        choose=sel&(pred>0)
        changed=np.where(np.repeat(choose,n),alt,base)
        r=movement(changed,base,f,i,y,np.repeat(sel,n))
        r.update(feeds_considered=int(sel.sum()),switched=int(choose.sum()),
                 higher_ndcg=int((choose&(reward>1e-9)).sum()),lower_ndcg=int((choose&(reward< -1e-9)).sum()),
                 expected_switch_gain=float(pred[choose].mean()) if choose.any() else None)
        return r
    out={}
    for name,shuffled in [('real',False),('shuffled',True)]:
        probe=model(interim,shuffled)
        pred=model(fit,shuffled)
        out[name]={'internal_chronological':check(probe,validate),
                   'early':check(pred,(t[a]>FIT_END)&(t[a]<=TUNE_END)),'late':check(pred,t[a]>TUNE_END)}
    (HERE/'switch.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out,flush=True)


if __name__=='__main__':
    main()
