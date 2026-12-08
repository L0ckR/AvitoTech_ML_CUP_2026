"""Freeze the source dose before readout on the two chronological official waves."""
import numpy as np

from .fit import WORK,write
from .infer import CHANNELS,KEYS
from ..data import ARCHIVE
from .....target_guided_updates.evaluate import assess,compare,official_scorer


GRID=(0.,1/32,1/16,1/8,1/4,1/2,1.)


def main():
    d=dict(np.load(ARCHIVE));z=dict(np.load(WORK/'val-scores.npz'));anc=np.load(WORK/'val-anchors.npz')
    f,i,b,y,off=[d[k] for k in ('f','i','b','y','off')]
    g=np.repeat(np.arange(len(off)-1),np.diff(off));judge=official_scorer()
    rows={p:np.flatnonzero(d[p][g]) for p in ('fit','cal','early','late')}
    fit=rows['fit'];s=np.diff(off)[d['fit']];ptr=np.r_[0,np.cumsum(s)]
    def rms(v):
        x=v[fit].astype('f8');m=np.add.reduceat(x,ptr[:-1])/s
        return float(np.sqrt(np.mean(np.add.reduceat((x-np.repeat(m,s))**2,ptr[:-1])/s)))
    base_scale=rms(b);scale={k:base_scale/rms(z[k]) for k in KEYS}
    # Real, donor, old and shuffled-training coefficients share the real scale for the
    # same aggregation depth. Give raw cosine and independent ordinary scores their own units.
    scale['ordinary']=base_scale/rms(z['ordinary'])
    for mode in (1,4):
        for name in CHANNELS:
            if name!='cosine':scale[name+str(mode)]=scale['real'+str(mode)]
    def score(p,k=None,w=0.,verified=False):
        ix=rows[p]
        score=b[ix] if w==0 else (b[ix].astype('f8')+(w*scale[k])*z[k][ix].astype('f8')).astype('f4')
        return assess(score,f[ix],i[ix],y[ix],judge if verified else None)
    baseline={p:score(p,verified=True) for p in ('cal','early','late')}
    cal={}
    for k in KEYS:
        cal[k]=[0. if a==0 else float((score('cal',k,a)['ndcg']-baseline['cal']['ndcg']).mean()) for a in GRID]
    doses={k:GRID[int(np.argmax(row))] for k,row in cal.items()}
    result={'incumbent_public':.3727161009,'grid':GRID,'scale':scale,'calibration_delta':cal,'dose':doses,'waves':{}}
    for p in ('early','late'):
        ix=rows[p];yy=y[ix];ref=baseline[p];wrow={'base':float(ref['ndcg'].mean()),'menus':int(d[p].sum()),'arms':{},'contrasts':{},'coverage':{}}
        for k in KEYS:
            dep=k[-1];common=doses['real'+dep] if k!='ordinary' else doses['real4']
            wrow['arms'][k]={}
            for name,alpha in [('own',doses[k]),('fixed_real',common),('eighth',.125)]:
                q=score(p,k,alpha,verified=name=='own' and k in ('real1','real4','ordinary'))
                wrow['arms'][k][name]=dict(alpha=alpha,ndcg=float(q['ndcg'].mean()),**compare(q,ref,yy))
        for depth in (1,4):
            real='real'+str(depth)
            groups=[(real,'ordinary'),(real,'sham_model'+str(depth)),(real,'cosine'+str(depth)),
                    ('donor_supported_real'+str(depth),'donor'+str(depth)),('old_supported_real'+str(depth),'old'+str(depth))]
            for left,right in groups:
                key=left+'__'+right;wrow['contrasts'][key]={}
                for name,a,v in [('own',doses[real],doses[right]),('fixed_real',doses[real],doses[real]),('eighth',.125,.125)]:
                    first,other=score(p,left,a),score(p,right,v)
                    wrow['contrasts'][key][name]=compare(first,other,yy)
            for k in ('own','donor','old'):
                q=(anc[k][d[p],:depth]>=0);wrow['coverage'][k+str(depth)]={'any':int(q.any(axis=1).sum()),'slots':int(q.sum())}
        result['waves'][p]=wrow
    write('official',result)
    print('alphas',doses,flush=True)
    for p,v in result['waves'].items():
        print(p,[(k,round(a['own']['delta'],7),round(a['eighth']['delta'],7)) for k,a in v['arms'].items()],flush=True)
if __name__=='__main__':main()
