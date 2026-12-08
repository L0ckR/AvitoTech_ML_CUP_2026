"""Compare centered joint estimates and controls at frozen training and validation splits."""
import numpy as np

from ..sequential_transducer.context_readout.fit import make_baseline
from ..target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer
from ..exact_covisits.revealed_anchor_choice.attributes.evaluate import fit_slate
from .graph import WORK,SETS,load,report


def source(values):
    out={}
    for tag in SETS[1:]:
        d=load(tag);v=values(tag)
        assert not (d['roster'][:,4]==d['roster'][:,5]).any()
        coverage=np.max(v[:,2].reshape(-1,4),axis=1)>0
        independent=np.ones(len(coverage),bool)
        if v.shape[1]>6:
            novel=np.max(abs(v[:,6]).reshape(-1,4),axis=1)>0
        else:novel=np.zeros_like(coverage)
        data={'diagonal':v[:,0],'joint':v[:,1],'joint_minus_diagonal':v[:,1]-v[:,0],
              'foreign_diagonal':v[:,3],'foreign_joint':v[:,4]}
        if v.shape[1]>6:
            data.update(expanded=v[:,1]+v[:,6],suppressor_only=v[:,6],foreign_expanded=v[:,4]+v[:,7])
        panels={}
        for name,keep in [('all',independent),('own_any_direct',coverage),('any_suppressor',novel)]:
            if not keep.any():continue
            tests={}
            for arm,x in data.items():
                a=x.reshape(-1,4)[keep].astype('f8')
                m=(a[:,0]-a[:,1])+(a[:,2]-a[:,3])
                direct=(a[:,0::2]-a[:,1::2]).ravel()
                def stats(g):
                    plus=int((g>0).sum());minus=int((g<0).sum());ties=len(g)-plus-minus
                    return dict(correct=plus,wrong=minus,tied=ties,half_tie_accuracy=(plus+ties/2)/len(g),
                                resolved_accuracy=plus/max(1,plus+minus))
                tests[arm]=dict(assignment=stats(m),within_single_buyer=stats(direct))
            panels[name]=dict(assignments=int(keep.sum()),arms=tests)
        out[tag]=panels
    report('source.json',out)
    return out


def target(values):
    d,b,fit,meta=make_baseline();f,i,y,t=[d[k] for k in ('f','i','y','t')]
    from ..exact_covisits.recent.evaluate import arrays
    keys,old,recent=arrays('val')
    np.testing.assert_array_equal(keys['feed_id'],f);np.testing.assert_array_equal(keys['item_id'],i)
    bank=old|recent
    z=load('val');np.testing.assert_array_equal(z['feed'],f);np.testing.assert_array_equal(z['item'],i)
    b=b.astype('f8');st,n=components(f);v=values('val')
    features=np.column_stack((v[:,0],v[:,1]-v[:,0],v[:,3],v[:,4]-v[:,3])).astype('f8')
    arms={'cofrequency':[0],'joint_only':None,'cofrequency_plus_joint_residual':[0,1],'sham_only':None,
          'cofrequency_plus_false_residual':[0,3]}
    if v.shape[1]>6:
        features=np.column_stack((features,v[:,6:8]))
        arms.update(expanded_names=[0,1,4],expanded_with_sham_suppression=[0,1,5],suppress_only=[4])
    # Use a common per-feed RMS on the official fitting data for a comparable signed
    # coefficient/dose on substituted histories. Standalone raw ridge also gets one coefficient.
    paired=[(0,2),(1,3)]+([(4,5)] if v.shape[1]>6 else [])
    features-=np.repeat(np.add.reduceat(features,st,axis=0)/n[:,None],n,axis=0)
    scales=np.sqrt((np.add.reduceat(features**2,st,axis=0)[fit[st]]/n[fit[st],None]).mean(0)).clip(1e-10)
    for a,sham in paired:scales[sham]=scales[a]
    raw_joint=features[:,0]+features[:,1];raw_sham=features[:,2]+features[:,3]
    rms=float(np.sqrt((np.add.reduceat(raw_joint**2,st)[fit[st]]/n[fit[st]]).mean()).clip(1e-10))
    x=np.column_stack((features/scales,raw_joint/rms,raw_sham/rms))
    arms['joint_only']=[x.shape[1]-2];arms['sham_only']=[x.shape[1]-1]
    weights={k:fit_slate(f[fit],y[fit],b[fit],x[fit][:,ids]) for k,ids in arms.items()}
    pred={k:x[:,ids]@weights[k] for k,ids in arms.items()}
    pred['joint_on_foreign_fixed']=x[:,-1]*weights['joint_only'][0]
    pred['sham_residual_fixed']=x[:,[0,3]]@weights['cofrequency_plus_joint_residual']
    if v.shape[1]>6:pred['expanded_foreign_suppression_fixed']=x[:,[0,1,5]]@weights['expanded_names']
    # Selection is allowed only on the sealed prior 2,524 feeds, tied -> smallest dose.
    cal=d['prior'];alpha=(0.,.5,1.)
    chosen={}
    for k,u in pred.items():
        metrics=[assess((b[cal]+a*u[cal]).astype('f4'),f[cal],i[cal],y[cal])['ndcg'].mean() for a in alpha]
        chosen[k]=alpha[int(np.argmax(metrics))]
    judge=official_scorer();out={}
    for tag,mask in dict(fit=fit,cal=cal,early=(t>FIT_END)&(t<=TUNE_END),late=t>TUNE_END).items():
        q=f[mask];yi=y[mask];ii=i[mask];bb=b[mask]
        starts,sz=components(q)
        base=assess(bb.astype('f4'),q,ii,yi,judge)
        results={};pairs={}
        for label,a in [('primary_calibrated',None),('diagnostic_one',1.)]:
            ranks={}
            for k,u in pred.items():
                w=chosen[k] if a is None else a
                score=(bb+w*u[mask]).astype('f4')
                r=base if not w else assess(score,q,ii,yi,judge)
                ranks[k]=r
                results.setdefault(label,{})[k]=dict(ndcg=float(r['ndcg'].mean()),dose=w,**compare(r,base,yi))
            pairs[label]={}
            comparisons=[('cofrequency_plus_joint_residual','cofrequency'),('joint_only','cofrequency'),
                         ('joint_only','joint_on_foreign_fixed'),('cofrequency_plus_joint_residual','sham_residual_fixed')]
            if v.shape[1]>6:comparisons+= [('expanded_names','cofrequency_plus_joint_residual'),('expanded_names','expanded_foreign_suppression_fixed')]
            for a1,b1 in comparisons:pairs[label][a1+' vs '+b1]=compare(ranks[a1],ranks[b1],yi)
        hit=v[mask,2]>0;multi=v[mask,2]>=2
        exposure={'any_direct_row':int(hit.sum()),'positive_direct_row':int((hit&(yi>0)).sum()),
                  'any_direct_feed':int(np.maximum.reduceat(hit,starts).sum()),'two_or_more_direct_rows':int(multi.sum()),
                  'two_or_more_positive_rows':int((multi&(yi>0)).sum())}
        if v.shape[1]>6:
            novel=v[mask,6]!=0
            exposure.update(suppressor_rows=int(novel.sum()),suppressor_positive_rows=int((novel&(yi>0)).sum()),
                            suppressor_without_direct=int((novel&~hit).sum()),
                            suppressor_positive_without_direct=int((novel&~hit&(yi>0)).sum()))
        if v.shape[1]>6:
            outside=novel&~bank[mask]
            exposure.update(suppressor_without_either_public_bank=int(outside.sum()),
                            positive_suppressor_without_either_public_bank=int((outside&(yi>0)).sum()),
                            direct_not_in_old_bank=int((hit&~old[mask]).sum()))
        oracles={}
        for name,support in [('rank_any_direct',hit),('promote_positives_only',hit),
                             ('rank_any_supported',hit|novel if v.shape[1]>6 else hit)]:
            movable=np.where(yi>0,100.,0. if name=='promote_positives_only' else -100.)*support
            r=assess((bb+movable).astype('f4'),q,ii,yi)
            oracles[name]=compare(r,base,yi)['delta']
        out[tag]=dict(feeds=len(starts),rows=len(q),positive_rows=int((yi>0).sum()),coverage=exposure,optimistic_leaky_ceiling=oracles,baseline=float(base['ndcg'].mean()),
                      models=results,comparisons=pairs)
    report('official.json',dict(baseline=meta,fit_5006_rms=scales.tolist(),joint_rms=rms,weights={k:w.tolist() for k,w in weights.items()},
                               prior_doses=chosen,waves=out))
    return out


def values(tag):
    v=np.load(WORK/(tag+'.npy'))
    return np.column_stack((v,np.load(WORK/(tag+'-suppress.npy'))))


if __name__=='__main__':
    source(values);target(values)
