"""Transfer the source-estimated third-list response while preserving the incumbent."""
import json

import numpy as np
from ...supervised_item_identity.evaluate import fit_weight
from ...supervised_item_identity.trajectory_choice.evaluate import extended
from ...target_guided_updates.consensus.evaluate import inputs
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,components,merge,official_scorer
from .fit import phi
from .data import HERE,WORK,ar


def main():
    d,metadata=inputs()
    f,i,t,y,b,cal=[d[k] for k in ('f','i','t','y','b','prior')]
    assert np.array_equal(ar(WORK,'val-f'),f) and np.array_equal(ar(WORK,'val-i'),i)
    raw,ranks,cat=(ar(WORK,'val-'+k) for k in ('x','ranks','cat'))
    real,sham=(ar(WORK,'val-'+k) for k in ('real','sham'))
    p=np.load(WORK/'parameters.npz')
    starts,n=components(f)
    signals={}
    for key,model,mat in [('real','real',real),('sham','sham',sham),('real_on_sham','real',sham)]:
        proj=np.zeros(len(f),'f8')
        for a in range(0,len(f),32768):
            span=slice(a,a+32768);feat=phi(raw[span],ranks[span],cat[span]);proj[span]=feat@p[model+'_projected']
        proj=np.repeat(n/(n-1),n)*(proj-np.repeat(np.add.reduceat(proj,starts)/n,n))
        signals[key]=mat@p[model+'_head']-proj
    rms=float(np.sqrt(np.mean((np.add.reduceat(signals['real']**2,starts)/n)[cal[starts]])))
    models={'base':b};params={}
    for k,v in signals.items():
        vv=v/max(rms,1e-8)
        models[k],params[k]=fit_weight(b,vv,d)
        models[k+'_min']=merge(b,vv,1/32)
    for k in ('sham','real_on_sham'):
        models[k+'_fixed']=merge(b,signals[k]/max(rms,1e-8),params['real']['weight'])
    judge=official_scorer()
    out=dict(common_scale=rms,weights=params,base_receipt_sha=metadata['prior_sha256'],waves={})
    for k,mask in [('calibration',cal),('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=[x[mask] for x in (f,i,y)]
        scores={m:assess(x[mask],ff,ii,yy,judge) for m,x in models.items()}
        pairs=[(m,'base') for m in models if m!='base']+[
            ('real',x) for x in ('sham','real_on_sham','sham_fixed','real_on_sham_fixed')]+[('real_min','sham_min')]
        values={a+'_vs_'+ref:extended(scores[a],scores[ref],yy,ff) for a,ref in pairs}
        out['waves'][k]=dict(feeds=len(scores['base']['ndcg']),ndcg={m:x['summary']['ndcg'] for m,x in scores.items()},
                             comparisons=values)
    (HERE/'official.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()
