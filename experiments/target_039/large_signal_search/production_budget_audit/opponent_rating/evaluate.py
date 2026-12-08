"""Temporal external evaluation against the held Public solution; equal weight per feed."""
import json
import numpy as np

from ...target_guided_updates.evaluate import assess, compare, official_scorer
from ...metric_calibrated_training.policy.method import WORK as SOURCE,segment_indices
from .stage import HERE,W,save

GRID=(0,1/16,1/8,1/4,.5,1.,2.)
RMS_GRID=(0,.01,.03,.1,.3)


def apply(base,signal,w):
    return base if w==0 else (base.astype('f8')+w*signal).astype('f4')


def rank_signal(d):
    item=d['i'];terms=np.load(W/'full-terms.npy');count=np.load(W/'full-degrees.npy',mmap_mode='r')
    ix=np.searchsorted(terms,item).clip(max=len(terms)-1)
    ix=np.where((item>0)&(terms[ix]==item),ix,0)
    arms={name:np.load(W/f'full-{name}.npy',mmap_mode='r')[ix].astype('f8') for name in
        ['joint','isolated','one_step','observed_expected','sham','sham_isolated']}
    arms['opponents']=arms['joint']-arms['isolated']
    arms['opponents_sham']=arms['sham']-arms['sham_isolated']
    return arms,count[ix]


def main():
    with np.load(SOURCE/'data.npz') as q:d={k:q[k] for k in q.files}
    s,degree=rank_signal(d)
    r={k:segment_indices(d['off'],np.flatnonzero(d[k])) for k in ['fit','cal','early','late']}
    def score(rows,values,judge=None):return assess(values,d['f'][rows],d['i'][rows],d['y'][rows],judge)
    cr,_=r['cal'];cb=d['b'][cr];cc=score(cr,cb)
    def select(base,signal,grid):
        nd=[score(cr,apply(base,signal[cr],w))['ndcg'].mean() for w in grid]
        return dict(weight=float(grid[int(np.argmax(nd))]),grid=list(map(float,grid)),full_cal_ndcg=list(map(float,nd)))
    selected={k:select(cb,v,GRID) for k,v in s.items()}
    with_iso=apply(cb,s['isolated'][cr],selected['isolated']['weight'])
    addition=select(with_iso,s['opponents'],GRID)
    rr,oo=r['fit'];n=np.diff(oo);st=oo[:-1]
    def rms(signal):
        v=signal[rr].astype('f8');v-=np.repeat(np.add.reduceat(v,st)/n,n)
        return float(np.sqrt(np.mean(np.add.reduceat(v*v,st)/n)))
    scales={k:rms(v) for k,v in s.items()};sigma=rms(d['b'])
    secondary={k:select(cb,s[k],[h*sigma/scales[k] for h in RMS_GRID]) for k in ['opponents','opponents_sham']}
    save(HERE/'frozen.json',dict(weights=selected,after_isolated=addition,extra_rms=secondary,sigma=sigma,arm_rms=scales))
    judge=official_scorer();waves={}
    for name,(rows,off) in r.items():
        base=d['b'][rows];y=d['y'][rows];supported=degree[rows]>0
        baseline=score(rows,base,judge)
        out={};sums={};comparisons={}
        for arm,signal in s.items():
            scenarios={'selected':selected[arm]['weight'],'unit':1.,'joint_dose':selected['joint']['weight']}
            if arm in secondary:scenarios['rms_grid']=secondary[arm]['weight']
            if arm=='opponents_sham':
                scenarios['same_as_opponents']=selected['opponents']['weight']
                scenarios['same_as_opponents_rms']=secondary['opponents']['weight']*scales['opponents']/scales['opponents_sham']
            for method,w in scenarios.items():
                value=score(rows,apply(base,signal[rows],w),judge if method=='selected' else None)
                sums[arm,method]=value;status=compare(value,baseline,y)
                out[arm+'_'+method]=dict(weight=w,full_ndcg=float(value['ndcg'].mean()),**status)
        initial=apply(base,s['isolated'][rows],selected['isolated']['weight'])
        iso=sums['isolated','selected']
        for arm in ['opponents','opponents_sham']:
            combined=score(rows,apply(initial,s[arm][rows],addition['weight']),judge)
            out[arm+'_over_isolated']=dict(full_ndcg=float(combined['ndcg'].mean()),vs_isolated=compare(combined,iso,y),vs_base=compare(combined,baseline,y))
        for arm in ('one_step','isolated','observed_expected','sham'):
            for method in ('selected','joint_dose'):
                comparisons['joint_minus_'+arm+'_'+method]=compare(sums['joint','selected'],sums[arm,method],y)
        for a,b in [('selected','same_as_opponents'),('rms_grid','same_as_opponents_rms')]:
            comparisons['opponents_minus_sham_'+a]=compare(sums['opponents',a],sums['opponents_sham',b],y)
        waves[name]=dict(feeds=len(off)-1,candidates=len(rows),positives=int(y.sum()),incumbent=float(baseline['ndcg'].mean()),
            support_rows=int(supported.sum()),support_positive_rows=int(y[supported].sum()),arms=out,contrasts=comparisons)
        print(name,'delta',[(k,out[k+'_selected']['delta']) for k in s],flush=True)
    save(HERE/'results.json',dict(waves=waves,weights=selected,incremental_weight=addition,relative=secondary))


if __name__=='__main__':main()
