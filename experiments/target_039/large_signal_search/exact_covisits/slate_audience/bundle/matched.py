"""Count reveal-one-positive comparisons where the observed graph distinguishes matched alternatives."""
import json

import numpy as np

from .model import HERE,Slate
from ..model import metadata
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END,TUNE_END


def main():
    d,b,_,_=make_baseline();q=metadata('val');f,i,y,t=(d[k] for k in ('f','i','y','t'));sl=Slate(f,i,q['category_id'].to_numpy(),b)
    frozen=json.loads((HERE/'frozen.json').read_text())['models']['all_multi']['theta'];theta={k:np.array(frozen[k]) for k in ('real','shuffled')};offsets={}
    for name,(left,right,typ) in sl.edges.items():offsets[name]=np.r_[0,np.bincount(sl.group[left],minlength=sl.groups).cumsum()]
    res={}
    for wave,rowmask in [('calibration',d['prior']),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        groups=np.flatnonzero(rowmask[sl.start]&(np.add.reduceat(y,sl.start)>=2));total_pairs=0;changed=0;feeds=set(); positives=[]
        stats={k:dict(graph_only_chose_positive=0,graph_only_chose_negative=0,graph_only_tie=0,fixed_incumbent=0,hurt_incumbent=0,full_score_correct=0,full_score_wrong=0,full_score_tie=0) for k in theta}
        for g in groups:
            a,n=sl.start[g],sl.size[g];s=slice(a,a+n);p=np.flatnonzero(y[s]>0);c=sl.cat[s];bins=sl.rank_bin[s];bb=b[s];mats={}
            for name,(left,right,typ) in sl.edges.items():
                lo,hi=offsets[name][g:g+2];x=left[lo:hi]-a;z=right[lo:hi]-a;M=np.zeros((n,n),'i1');M[x,z]=M[z,x]=typ[lo:hi];mats[name]=M
            for anchor in p:
                for target in p[p!=anchor]:
                    neg=np.flatnonzero((y[s]==0)&(c==c[target])&(bins==bins[target]));total_pairs+=len(neg)
                    if not len(neg):continue
                    distinguish=np.zeros(len(neg),bool)
                    for M in mats.values():distinguish|=(M[anchor,target]!=M[anchor,neg])
                    neg=neg[distinguish];changed+=len(neg)
                    if not len(neg):continue
                    feeds.add(int(g));positives.append((int(g),int(anchor),int(target)))
                    base=bb[target].astype(float)-bb[neg].astype(float)
                    for name,M in mats.items():
                        weight=np.r_[0.,theta[name][1:]];contrast=weight[M[anchor,target]]-weight[M[anchor,neg]];score=base+contrast;st=stats[name]
                        st['graph_only_chose_positive']+=int((contrast>0).sum());st['graph_only_chose_negative']+=int((contrast<0).sum());st['graph_only_tie']+=int((contrast==0).sum())
                        st['fixed_incumbent']+=int(((base<0)&(score>0)).sum());st['hurt_incumbent']+=int(((base>0)&(score<0)).sum());st['full_score_correct']+=int((score>0).sum());st['full_score_wrong']+=int((score<0).sum());st['full_score_tie']+=int((score==0).sum())
        res[wave]=dict(all_matched_comparisons=total_pairs,comparisons_with_different_type_in_at_least_one_graph=changed,distinct_feeds=len(feeds),distinct_directed_positive_pairs=len(positives),models=stats)
        print(wave,res[wave],flush=True)
    dst=HERE/'matched.json';dst.write_text(json.dumps(dict(selection='same feed, category of target and negative, base rank quintile; any distinction in edge type to a revealed positive under real OR placebo; same set for both. Counts are comparisons with shared buyers, not independent replicates.',results=res),indent=2)+'\n')

if __name__=='__main__':main()
