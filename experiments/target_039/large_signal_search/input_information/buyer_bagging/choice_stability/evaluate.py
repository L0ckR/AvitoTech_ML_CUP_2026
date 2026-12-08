"""Calibrate on competitors held out in the earlier time period; transport to both later waves."""
import argparse
import json
from pathlib import Path
import numpy as np

from ....catalog_comparisons.missing_history_context.direct.evaluate import fit_readout
from ....production_budget_audit.evaluation.score import inputs, assess, compare, components, official_scorer

HERE=Path(__file__).resolve().parent
ROOT=Path('/tmp/avito-buyer-bagging-choice')
SEEDS=(42,666,2026)


def pair_features(prod, full, bags, controls, item):
    n=len(item)
    if n==1:
        return np.zeros((1,4))
    top=np.lexsort((item,-full))[:10]
    w=np.exp(full[top]-full[top].max())+1e-16
    matrix=np.broadcast_to(w,(n,len(top))).copy()
    matrix[top,np.arange(len(top))]=0
    matrix/=matrix.sum(1)[:,None]
    def pairs(x):
        return x[:,None]-x[None,top]
    bg=bags[:,:,None]-bags[:,None,top]
    cg=controls[:,:,None]-controls[:,None,top]
    sensitive=bg-cg
    deviation=sensitive.std(0)
    share=deviation/(deviation+cg.std(0)+.02)
    moved=np.not_equal(bg>0,cg>0).mean(0)
    change=pairs(full)-pairs(prod)
    vals=(sensitive.mean(0),((bg>0).astype('f8')-(cg>0)).mean(0),change*share,change*moved)
    return np.column_stack([(matrix*v).sum(1) for v in vals])


def columns(phase):
    work=Path('/tmp/avito-buyer-bagging-'+phase)
    fraw,iraw,yraw,braw,_,waves=inputs()
    x=None
    for seed in SEEDS:
        with np.load(work/f'seed-{seed}.npz') as store:
            rows=store['rows']
            held=store['row_fold']<0
            ref=rows[held]
            if x is None:
                rows0=ref
                f,i=fraw[ref],iraw[ref]
                st,n=components(f)
                x=np.zeros((len(f),4),'f8')
                fullref=np.zeros(len(f),'f8')
            np.testing.assert_array_equal(rows0,ref)
            prod,full=[store[k][held].astype('f8') for k in ('production','full2pass')]
            fullref+=full/3
            bags,controls=[np.stack([store[k+str(j)][held] for j in range(3)]).astype('f8') for k in ('bag','full')]
            for a,size in zip(st,n):
                sl=slice(a,a+size)
                x[sl]+=pair_features(prod[sl],full[sl],bags[:,sl],controls[:,sl],i[sl])/3
    ROOT.mkdir(exist_ok=True,parents=True)
    sh=np.empty_like(x)
    singleton=0
    for a,size in zip(st,n):
        sl=slice(a,a+size)
        rank=np.lexsort((i[sl],-fullref[sl]))+a
        for left in range(0,size,8):
            part=rank[left:left+8]
            if len(part)==1: singleton+=1
            shuffled=part[np.argsort(((i[part].astype('u8')^np.uint64(933977))*np.uint64(11400714819323198485)))]
            sh[shuffled]=x[np.roll(shuffled,1)]
    if phase=='earlier':
        with np.load(work/'surrogate-early.npz') as z:
            take=z['row_fold']<0
            np.testing.assert_array_equal(z['rows'][take],ref)
            base=z['with_full2pass'][take].astype('f4')
    else:
        base=braw[ref]
    np.savez(ROOT/(phase+'.npz'),rows=ref,x=x,sh=sh,baseline=base)
    return dict(feeds=len(st),rows=len(f),stratified_singleton_items=singleton)


def run(phase):
    stat=columns(phase)
    fraw,iraw,yraw,braw,_,waves=inputs()
    early=np.load(ROOT/'earlier.npz')
    r=early['rows']
    train=np.ones(len(r),bool)
    if phase=='earlier':
        fits={}
        for k in ('x','sh'):
            _,fits[k]=fit_readout(early[k],early['baseline'],yraw[r],fraw[r],train)
        (HERE/'frozen.json').write_text(json.dumps(dict(roster=stat,weights=fits),indent=2)+'\n')
        return
    lb=json.loads((HERE/'frozen.json').read_text())['weights']
    z=np.load(ROOT/'outer.npz')
    rr=z['rows']
    assert np.array_equal(waves['early'][rr]|waves['late'][rr],np.ones(len(rr),bool))
    judge=official_scorer()
    results={}
    for phase in ['early','late']:
        m=waves[phase][rr]
        fr,ic,yl,bc=[a[rr][m] for a in (fraw,iraw,yraw,braw)]
        met=lambda x:assess(x,fr,ic,yl,judge)
        base=met(bc)
        models={}
        for name,design,wt in [('owned','x','x'),('wrong_data','sh','x'),('trained_sham','sh','sh')]:
            estimate=(bc.astype('f8')+z[design][m]@lb[wt]['weights']).astype('f4')
            models[name]=met(estimate)
        # Check sensitivity on raw, fully retrained ranking without the Public overlays.
        with np.load('/tmp/avito-buyer-bagging-outer/seed-42.npz') as pack:
            take=pack['row_fold']<0
        baseline=np.mean([np.load('/tmp/avito-buyer-bagging-outer/seed-'+str(s)+'.npz')['full2pass'][take][m] for s in SEEDS],axis=0,dtype='f8')
        models['standalone']=met((baseline+z['x'][m]@lb['x']['weights']).astype('f4'))
        results[phase]=dict(feeds=len(base['ndcg']),to_public={k:compare(v,base,yl) for k,v in models.items() if k!='standalone'},
            relative_to_wrong=compare(models['owned'],models['wrong_data'],yl),
            relative_to_trained_sham=compare(models['owned'],models['trained_sham'],yl),
            same_change_vs_standalone=compare(models['standalone'],met(baseline.astype('f4')),yl))
    (HERE/'results.json').write_text(json.dumps(dict(roster=stat,results=results),indent=2)+'\n')
    print({k:v['to_public']['owned']['delta'] for k,v in results.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=['earlier','outer'])
    run(p.parse_args().phase)
