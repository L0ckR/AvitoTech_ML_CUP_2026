"""Position-only assignment, downstream reach, and the exact scalar oracle of an existing r02 update."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-crossed-slate-r02');PILOT=WORK/'pilot';TRAJ=Path('/tmp/avito-supervised-item-identity/trajectory-choice');STAGE=Path('/tmp/avito-sequential-transducer/train')
TAGS=('early-same','early-diff','late-same','late-diff','late-same-near','late-diff-near')


def save(name,d):
    path=HERE/name;tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def feed_depths():
    parts=sorted(STAGE.glob('[0-9][0-9][0-9]'));assert len(parts)==512
    maximum=max(int(np.load(p/'feed.npy',mmap_mode='r').max()) for p in parts);last=np.full(maximum+1,-1,'i2');end=last.copy()
    for p in parts:
        val=lambda k:np.load(p/(k+'.npy'),mmap_mode='r');off=val('offset')[:-1];pos=val('pos');size=val('size');f=val('feed');e=np.maximum.reduceat(pos,off);edge=np.repeat(e,size)
        usable=(pos>0)&(pos<edge)&((edge>=30)|(pos!=edge-2));highest=np.maximum.reduceat(np.where(usable&(val('target')>0),pos,-1),off)
        end[f]=e;last[f]=highest
    return last,end


def fetch(tag,last,end,subset):
    roster=np.load(TRAJ/tag/'roster.npy',mmap_mode='r');pos=np.load(TRAJ/tag/'pos.npy',mmap_mode='r').reshape(-1,2,2)
    if subset is not None:roster=roster[subset];pos=pos[subset]
    ff=roster[:,2:4];n=end[ff];u=last[ff];assert (n>=pos.max(2)).all() and (u>=pos[:,:,0]).all()
    return np.asarray(pos,'f8'),u,n


def design(pos,end):
    end=end[:,:,None];frac=pos/np.maximum(end,1.);distance=end-pos
    blocks=np.concatenate([(pos[...,None]<=np.array([2,5,10,20,40,80,160])),(frac[...,None]<=np.array([.05,.1,.25,.5,.75,.9])),(distance[...,None]<=np.array([1,3,7,15]))],axis=-1).astype('f8')
    return (blocks[:,:,0]-blocks[:,:,1]).sum(1)


def fit(x):
    # Symmetric conditional likelihood: no constant term, swapping both winner signs negates every feature.
    def obj(w):
        s=x@w
        return np.logaddexp(0.,-s).mean()+.001*(w@w),-(expit(-s)@x)/len(x)+.002*w
    ans=minimize(obj,np.zeros(x.shape[1]),method='L-BFGS-B',jac=True,options={'ftol':1e-13,'gtol':1e-8});assert ans.success;return ans.x


def accuracy(s):return float(((s>0)+.5*(s==0)).mean()) if len(s) else None

def subsets(pos,z,end):
    c=pos[:,:,0];n=pos[:,:,1];rank=np.sort(c,axis=1);rival=np.sort(n,axis=1);favorable=(rank<=rival).all(1)&(rank<rival).any(1);adverse=(rank>=rival).all(1)&(rank>rival).any(1)
    return dict(all=np.ones(len(c),bool),same_display_order=np.sign(c[:,0]-n[:,0])!=np.sign(c[:,1]-n[:,1]),
                first_order_earlier=favorable, first_order_later=adverse, mixed_dominance=~(favorable|adverse),identical_sorted_positions=(rank==rival).all(1),
                negative_above_nonedge_positive_both=(n<z).all(1), other_negative_visibility=~(n<z).all(1),
                third_positive_below_both_in_both=(pos.max(2)<z).all(1),other_third_visibility=~(pos.max(2)<z).all(1),
                both_third_positives_and_near=((pos.max(2)<z)&(abs(c-n)<=10)).all(1))


def metadata(last,end):
    allx=[];samples=[];early={};hold={};visibility_fit={name:[] for name in ('negative_above_nonedge_positive_both','other_negative_visibility','third_positive_below_both_in_both','other_third_visibility')}
    for tag in TAGS:
        pos,lastpos,maxpos=fetch(tag,last,end,None);x=design(pos,maxpos);groups=subsets(pos,lastpos,maxpos)
        z={k:int(v.sum()) for k,v in groups.items()};z['third_nonedge_at_least_one']=int((pos.max(2)<lastpos).any(1).sum());
        z['identical_relative_linear_gap']=int(np.isclose(((pos[:,:,0]-pos[:,:,1])/maxpos).sum(1),0,atol=1e-10,rtol=0).sum())
        z['identical_absolute_linear_gap']=int(((pos[:,:,0]-pos[:,:,1]).sum(1)==0).sum());
        if tag.startswith('early'):
            with np.load(PILOT/(tag+'.npz')) as d: ix=d['indices']
            early[tag]=dict(full=z,pilot={k:int(v[ix].sum()) for k,v in groups.items()});allx.append(x);samples.append(x[ix]);
            for group,values in visibility_fit.items():values.append(x[groups[group]])
        else:hold[tag]=(z,x,groups)
    wfull=fit(np.vstack(allx));wpilot=fit(np.vstack(samples));w_by={k:fit(np.vstack(v)) for k,v in visibility_fit.items()};ro={}
    for k,(fst,x,s) in hold.items():
        ro[k]=dict(counts=fst,conditional_refit_position_accuracy={group:accuracy((x@v)[s[group]]) for group,v in w_by.items()},position_only_accuracy={nm:{name:accuracy((x@w)[m]) for name,m in s.items()} for nm,w in [('pilot_fit',wpilot),('full_fit',wfull)]})
    save('position-only.json',dict(fit='conditional pair logistic, no intercept, 17 position threshold features shared by two buyers, only original source earlier timestamp',absolute_position_thresholds=[2,5,10,20,40,80,160],relative_depth_thresholds=[.05,.1,.25,.5,.75,.9],distance_from_last_thresholds=[1,3,7,15],L2=.002,early=early,held=ro,
                                 coefficients_full=wfull.tolist(),coefficients_pilot=wpilot.tolist(),coefficients_by_visibility={k:v.tolist() for k,v in w_by.items()},special_positions_removed='0, last, last-2 when last<30. Third positive below both candidates is invariant to switching within the pair. Membership is known only in source from other observed targets.'))
    return wfull


def scale_oracle(base,d):
    # On lambda>=0, the finite sample 0-1 objective changes only at each positive -b/d crossing.
    base=base.astype(float);d=d.astype(float)
    if not len(d):return None
    allowed=(d!=0)&((-base*d)>0); crossing=-base[allowed]/d[allowed];order=np.argsort(crossing);x=crossing[order];sgn=np.sign(d[allowed][order]);zero=base==0
    at_zero=accuracy(base);right=(np.sum(base>0)+np.sum(zero&(d>0))+.5*np.sum(zero&(d==0)))/len(d);best=max(at_zero,right);best_scale=0. if at_zero>=right else float((x[0]/2) if len(x) else 1)
    if len(x):
        start=np.r_[0,np.flatnonzero(np.diff(x))+1];threshold=x[start];v=right+np.cumsum(np.add.reduceat(sgn,start))/len(d);ind=int(np.argmax(v))
        if v[ind]>best:
            best=float(v[ind]);best_scale=float((threshold[ind]+threshold[ind+1])/2) if ind+1<len(v) else float(threshold[ind]+1)
    assert abs(accuracy(base+best_scale*d)-best)<1e-10
    return dict(original_accuracy=at_zero,alpha1_accuracy=accuracy(base+d),best_accuracy=best,oracle_delta=best-at_zero,representative_best_global_nonnegative_scale=best_scale,
        separate_example_label_oracle_ceiling=float(np.mean(np.maximum((base>0)+.5*(base==0), (d>0)+.5*((d==0)&(base==0))))),rows=len(d))


def scores(last,end,w):
    out={};combined={};keys=['base','real','ordinary','shuffled'];stored=json.loads((HERE/'position-only.json').read_text());w_group={g:np.array(v) for g,v in stored['coefficients_by_visibility'].items()}
    for tag in TAGS[2:]:
        path=WORK/('source-'+tag+'.npz');data=np.load(path);pos,lastpos,maxpos=fetch(tag,last,end,None);np.testing.assert_array_equal(data['positions'],pos);np.testing.assert_array_equal(data['roster'],np.load(TRAJ/tag/'roster.npy',mmap_mode='r'))
        x=design(pos,maxpos);n=x@w;groups=subsets(pos,lastpos,maxpos);vals={k:np.diff(-data[k].astype('f8').reshape(-1,2,2),axis=2).sum(1).ravel() for k in keys}
        v0=vals['base'];d=vals['real']-v0;sub={}
        for name,m in groups.items():
            if not m.any():continue
            base=v0[m];update=d[m];off=n[m];rho=float(np.corrcoef(base,off)[0,1]) if len(off)>1 and off.std()>0 and base.std()>0 else None
            sub[name]=dict(rows=int(m.sum()),acc={k:accuracy(v[m]) for k,v in vals.items()},base_nll=float(np.logaddexp(0,-base).mean()),base_wrong_pos_help=int(((base<0)&(off>0)).sum()),
                base_pos_augment=accuracy(base+off),base_pos_subtract=accuracy(base-off),base_wrong=int((base<0).sum()),position_only=accuracy(off),base_position_correlation=rho,
                real_update_oracle=scale_oracle(base,update),real_update_with_position_oracle=scale_oracle(base+off,update),conditional_vs_ordinary_direction_oracle=scale_oracle(base,vals['real'][m]-vals['ordinary'][m]),
                frozen_repaired=int(((base<0)&(vals['real'][m]>0)).sum()),frozen_harmed=int(((base>0)&(vals['real'][m]<0)).sum()))
        for g,weights in w_group.items():
            s=groups[g];bias=(x@weights)[s];b=v0[s];real=vals['real'][s];sub[g].update(refit_position_only=accuracy(bias),frozen_r02_minus_refit_position_accuracy=accuracy(b)-accuracy(bias),frozen_ranker_proper_loss=float(np.logaddexp(0.,-b).mean()),refit_position_only_nll=float(np.logaddexp(0.,-bias).mean()),r02_wins_vs_position=int(((b>0)&(bias<0)).sum()),position_wins_vs_r02=int(((bias>0)&(b<0)).sum()),both_wrong=int(((bias<0)&(b<0)).sum()),refit_bias_full_and_ranker_middle=(accuracy(real+bias)))
        standalone={k:scale_oracle(v0,vals[k]-v0) for k in keys[1:]}
        if 'near' not in tag:combined[tag]=(v0,d)
        out[tag]=dict(segments=sub,all_arm_upper_bounds=standalone)
    b=np.concatenate([v[0] for v in combined.values()]);d=np.concatenate([v[1] for v in combined.values()]);
    save('score-oracle.json',dict(interpretation='Finite sample optimistic oracle on the fixed source margin direction only. Scores are assignment accuracy, not per-feed NDCG; no upper bound for a newly trained nonlinear model. The base checkpoint trained on all production feeds and their labels. Late buyers are unseen only by adaptation.',
                                  waves=out,pooled_wide_single_positive_scale_oracle=scale_oracle(b,d)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['position','scores']);cmd=p.parse_args().action
    last,e=feed_depths()
    if cmd=='position':metadata(last,e)
    else:scores(last,e,np.array(json.loads((HERE/'position-only.json').read_text())['coefficients_full']))
