"""Higher-displacement placebo: one independent conditional-nuisance draw per fixed menu."""
import numpy as np

from ...metric_calibrated_training.policy.method import WORK as SOURCE,segment_indices
from ...target_guided_updates.evaluate import assess,compare
from .model import FIELDS,choices,compare as compare_source,moments,optimize
from .evaluate import GRID,apply
from .native import lib,ptr
from .stage import HERE,W,NB,load,save


def sampled_choices(d,seed):
    # Per-row cumulative masses are cheap to compute for bounded batches of
    # complete feeds. Subtraction of the prefix produces a per-feed CDF.
    rng=np.random.default_rng(seed);off=d['off'];prior=d['prior'];out=np.empty(len(d['f']),'i2')
    for begin in range(0,len(out),4096):
        end=min(begin+4096,len(out));local=off[begin:end+1]-off[begin];n=np.diff(local)
        probs=prior[off[begin]:off[end]].astype('f8');cdf=np.r_[0.,probs.cumsum()]
        v=rng.random(len(n))*(cdf[local[1:]]-cdf[local[:-1]])+cdf[local[:-1]]
        picks=np.searchsorted(cdf,v,side='right')-1-local[:-1]
        assert np.all((picks>=0)&(picks<n))
        out[begin:end]=picks
    return out


def run(scope):
    data={k:load(k,FIELDS) for k in ('train','hold')};fit=['train'] if scope=='early' else ['train','hold']
    for k,d in data.items():d['idx']=np.load(W/f'{scope}-idx-{k}.npy',mmap_mode='r')
    wins=choices(data,fit,'cell',NB,'chosen')
    eta,_,_=optimize(data,fit,'cell',wins,np.zeros(NB),scope+' nuisance-null');w=np.exp(eta)
    stats={}
    for j,(k,d) in enumerate(data.items()):
        prior=np.empty(len(d['cell']),'f4');lib().probabilities(len(d['size']),*ptr(d['off'],d['cell'],w,prior));d['prior']=prior
        d['sampled']=sampled_choices(d,810827+j);stats[k]=dict(cases=len(d['f']),changed=int((d['sampled']!=d['chosen']).sum()))
    degrees=np.load(W/f'{scope}-degrees.npy',mmap_mode='r');counts=choices(data,fit,'idx',len(degrees),'sampled')
    zero=np.zeros(len(degrees));z0=moments(data,fit,'idx',zero)
    a,_,_=optimize(data,fit,'idx',counts,zero,scope+' sampled sham',zero_mom=z0)
    np.save(W/f'{scope}-sampled.npy',a.astype('f4'))
    if scope=='early':stats['later_unseen_buyers']=compare_source(data,'hold',{'sampled_sham':a},degrees)
    return stats


def main():
    stats={k:run(k) for k in ('early','full')}
    with np.load(SOURCE/'data.npz') as arc:d={k:arc[k] for k in arc.files}
    terms=np.load(W/'full-terms.npy');ix=np.searchsorted(terms,d['i']).clip(max=len(terms)-1);ix=np.where(terms[ix]==d['i'],ix,0)
    signal=np.load(W/'full-sampled.npy',mmap_mode='r')[ix]
    import json
    selected=json.loads((HERE/'frozen.json').read_text())['weights']['joint']['weight']
    def one(t,w):
        rows,_=segment_indices(d['off'],np.flatnonzero(d[t]));b,f,i,y=(d[s][rows] for s in ('b','f','i','y'))
        ref=assess(b,f,i,y);rank=assess(apply(b,signal[rows],w),f,i,y);return compare(rank,ref,y)
    cal=[one('cal',k)['delta'] for k in GRID];weight=GRID[int(np.argmax(cal))]
    stats['official']=dict(weight=weight,cal_grid=cal,matched_joint_dose=selected,waves={t:{'selected':one(t,weight),'joint_dose':one(t,selected),'unit':one(t,1.)} for t in ('early','late')})
    save(HERE/'conditional-null.json',stats)


if __name__=='__main__':main()
