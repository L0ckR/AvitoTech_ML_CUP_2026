"""Keep common third IDs in each buyer's own context and exchange only nonshared alternatives."""
import json

import numpy as np
from .audit import surface
from .data import ar,HERE,WORK,TRAJ,ROOT,TAGS
from .fit import load,accuracy


def menus(rosters):
    needed=np.unique(np.concatenate([v[:,2:4].ravel() for v in rosters.values()]))
    found={}
    for p in sorted((ROOT/'train').glob('[0-9][0-9][0-9]')):
        feed=ar(p,'feed');k=np.searchsorted(needed,feed).clip(max=len(needed)-1)
        select=np.flatnonzero(needed[k]==feed)
        if not len(select):continue
        ids,x,c,off=(ar(p,k) for k in ['iid','x','cat','offset'])
        for local in select:
            span=slice(off[local],off[local+1])
            found[int(feed[local])]=(ids[span].copy(),x[span].copy(),c[span].copy())
    assert len(found)==len(needed)
    return found


def main():
    sd=np.array(json.loads((HERE/'bank.json').read_text())['scale']);p=np.load(WORK/'parameters.npz')
    rosters={k:ar(TRAJ/k,'roster') for k in TAGS[2:]}
    archive=menus(rosters)
    out={}
    def metrics(z):
        m=z[:,:,0]-z[:,:,1];joint=m.sum(1)
        return dict(accuracy=accuracy(joint),per_display_accuracy=accuracy(m),
                    logloss=float(np.mean(np.logaddexp(0,-joint))),correct=int((joint>0).sum()))
    for tag,ro in rosters.items():
        d=load(tag);new=np.zeros((len(ro),2,2,22),'f4')
        sizes=np.zeros((len(ro),3),'i4')
        for i,row in enumerate(ro):
            a,b,fs,ft=row[:4]
            collection=[]
            for f in (fs,ft):
                ids,x,cat=archive[int(f)];other=(ids!=a)&(ids!=b)
                assert other.sum()==len(ids)-2
                collection.append((ids[other],x[other],cat[other],x[~other],cat[~other],ids[~other]))
            common=np.intersect1d(collection[0][0],collection[1][0])
            sizes[i]=len(collection[0][0]),len(collection[1][0]),len(common)
            for j,(here,there) in enumerate([(collection[0],collection[1]),(collection[1],collection[0])]):
                keep=np.isin(here[0],common);replace=~np.isin(there[0],common)
                x=np.concatenate([here[1][keep],there[1][replace]])
                cat=np.r_[here[2][keep],there[2][replace]]
                for col,id_ in enumerate((a,b) if j==0 else (b,a)):
                    ix=np.flatnonzero(here[5]==id_)[0]
                    new[i,j,col]=surface(here[3][ix],cat,x,here[4][ix],sd).mean(0)
        nuisance=np.column_stack([d['own'],d['nuisance']])@p['baseline']
        intercept=nuisance-d['own']@p['real_projected']-p['real_bias']
        true=(intercept+d['real']@p['real_head']).reshape(-1,2,2)
        swapped=(intercept+new.reshape(-1,22)@p['real_head']).reshape(-1,2,2)
        denominator=sizes[:,0]+sizes[:,1]-sizes[:,2]
        scores={}
        for k,keep in [('all',np.ones(len(ro),bool)),('at_least_one_shared_third',sizes[:,2]>0),
                       ('no_shared_third',sizes[:,2]==0)]:
            if not keep.any():continue
            actual,other=true[keep],swapped[keep]
            mt=(actual[:,:,0]-actual[:,:,1]).sum(1)
            ms=(other[:,:,0]-other[:,:,1]).sum(1)
            scores[k]=dict(assignments=int(keep.sum()),actual=metrics(actual),swapped=metrics(other),
                           actual_correct_swapped_wrong=int(((mt>0)&(ms<0)).sum()),
                           actual_wrong_swapped_correct=int(((mt<0)&(ms>0)).sum()))
        out[tag]=dict(median_jaccard=float(np.median(sizes[:,2]/denominator)),median_shared=float(np.median(sizes[:,2])),
                      same_third_id_set=int(((sizes[:,0]==sizes[:,2])&(sizes[:,1]==sizes[:,2])).sum()),scores=scores)
    (HERE/'membership.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
