"""Conditional source updates on the native score margin; protected full-slate transfer."""
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.optimize import minimize
from scipy.special import expit

from experiments.target_039.cross_seed_latents.extract_seed42 import SEED42
from experiments.neural_fulltrain_20261117.compare import digest
from ....bracketed_choices import native
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, components, official_scorer
from ...subtypes.train import fake_winners
from .source import WORK, write

GRID = [0,1/32,1/16,1/8,1/4]
VAL_REPS = Path('/tmp/avito-cross-seed-latents-039')


def load_source():
    table = pl.read_parquet(WORK/'roster.parquet').sort('feed_id')
    values={k:[] for k in ('feed','logits','rep','rank','control')}
    for b in range(len(native.groups())):
        with np.load(WORK/f'encoded-{b}.npz') as src:
            for k,v in values.items(): v.append(src[k])
    order=np.argsort(np.concatenate(values['feed']))
    out={k:np.concatenate(v)[order] for k,v in values.items()}
    np.testing.assert_array_equal(out['feed'],table['feed_id'])
    out.update({k:table[k].to_numpy() for k in ('size','split','uid','distance','gap','strict','same_event')})
    out['positions']=np.column_stack((table['pos_a'],table['pos_b'],out['control'][:,2]))
    out['items']=np.column_stack((table['a_item'],table['b_item'],out['control'][:,1]))
    return out


def encode_screen(position,size):
    p=position.astype('f8')
    return np.stack((np.log1p(p),p/size[:,None],p<5,p<10),axis=-1)


def train(src):
    x=src['rep'].astype('f8')
    logits=src['logits'].astype('f8')
    fit=src['split']==1
    sd=np.maximum(x[fit].std(axis=(0,1)),.025)
    screen=encode_screen(src['positions'],src['size'])
    placebo,_=fake_winners(dict(positions=src['positions'][fit,:2],items=src['items'][fit,:2],size=src['size'][fit],
        old_t=np.zeros(fit.sum(),'i4'),new_t=src['gap'][fit],category=np.zeros((fit.sum(),2),'i1')))
    report,weights={},{}
    for arm,neg in [('real',1),('ordinary',2),('sham',1)]:
        sign=1-2*placebo.astype('f8') if arm=='sham' else np.ones(fit.sum())
        hidden=(x[fit,0]-x[fit,neg])/sd
        nuisance=screen[fit,0]-screen[fit,neg]
        z=np.column_stack((hidden,nuisance))*sign[:,None]
        anchor=(logits[fit,0]-logits[fit,neg])*sign
        ridge=np.r_[np.full(len(sd),.08),np.full(nuisance.shape[1],.02)]
        def objective(w):
            margin=anchor+z@w
            return np.logaddexp(0,-margin).mean()+.5*(w*ridge)@w, -(z.T@expit(-margin))/len(z)+ridge*w
        opt=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',
                     options=dict(maxiter=250,gtol=1e-8,ftol=1e-12))
        assert opt.success
        weights[arm]=opt.x[:len(sd)]/sd
        report[arm]=dict(steps=int(opt.nit),objective=float(opt.fun),screen=opt.x[len(sd):].tolist(),
                         gradient_max=float(np.abs(opt.jac).max()))
    return weights,report


def source_held(src,weights):
    held=src['split']==2
    scores=src['logits'].astype('f8')
    result={}
    for name,sub in [('all',held),('same_event',held&src['same_event']),('strict',held&src['strict']),
                     ('same_event_near',held&src['same_event']&(src['distance']<=10)),
                     ('within_day',held&(src['gap']<=86400)),('positive_was_higher',held&(src['positions'][:,0]<src['positions'][:,1])),
                     ('positive_was_lower',held&(src['positions'][:,0]>src['positions'][:,1]))]:
        sp=scores[sub]
        res={'buyers':len(sp)}
        for pair,k in [('delayed',1),('ordinary',2)]:
            base=sp[:,0]-sp[:,k]
            dd=src['rep'][sub,0].astype('f8')-src['rep'][sub,k]
            res[pair]={}
            for arm,w in [('native',np.zeros(dd.shape[1])),*weights.items()]:
                v=base+dd@w
                res[pair][arm]=dict(accuracy=float(np.mean((v>0)+.5*(v==0))),loss=float(np.logaddexp(0,-v).mean()),
                    corrected=int(np.count_nonzero((base<0)&(v>0))),spoiled=int(np.count_nonzero((base>0)&(v<0))))
        result[name]=res
    result['held_median_absolute_native_margin_B_C']=float(np.median(np.abs(scores[held,1]-scores[held,2])))
    return result


def full(weights):
    d,b,fit,_=make_baseline()
    f,i,y,t,cal=[d[k] for k in ('f','i','y','t','prior')]
    key=pl.read_parquet(VAL_REPS/'seed42-keys.parquet')
    manifest=json.loads((VAL_REPS/'seed42-manifest.json').read_text())
    assert manifest['checkpoint_sha256']==digest(SEED42) and manifest['keys_sha256']==digest(VAL_REPS/'seed42-keys.parquet')
    assert manifest['hidden_sha256']==digest(VAL_REPS/'seed42-hidden.npy')
    m=np.lexsort((key['item_id'].to_numpy(),key['feed_id'].to_numpy()))
    np.testing.assert_array_equal(key['feed_id'].to_numpy()[m],f)
    np.testing.assert_array_equal(key['item_id'].to_numpy()[m],i)
    np.testing.assert_array_equal(key['target'].to_numpy()[m],y)
    hidden=np.load(VAL_REPS/'seed42-hidden.npy',mmap_mode='r')
    state=torch.load(SEED42,weights_only=True,map_location='cpu')['state_dict']
    hweight=next(v.numpy()[0] for k,v in state.items() if k.startswith('head.') and k.endswith('.weight') and v.shape==(1,128))
    hbias=next(float(v.item()) for k,v in state.items() if k.startswith('head.') and k.endswith('.bias') and v.shape==(1,))
    test=np.arange(0,len(hidden),100)
    np.testing.assert_allclose(hidden[test]@hweight+hbias,key['raw'].to_numpy()[test],rtol=0,atol=2e-5)
    weights['real_minus_ordinary']=weights['real']-weights['ordinary']
    names=list(weights)
    co=np.stack(list(weights.values()),axis=-1)
    out=np.empty((len(f),len(names)),'f8')
    for start in range(0,len(hidden),32768):
        ix=slice(start,start+32768)
        out[ix]=hidden[m[ix]].astype('f8')@co
    starts,n=components(f); repeat=lambda a:np.repeat(a,n,axis=0)
    b0=b.astype('f8')-repeat(np.add.reduceat(b.astype('f8'),starts)/n)
    out-=repeat(np.add.reduceat(out,starts,axis=0)/n[:,None])
    weight=1/repeat(n)[fit]
    weight/=weight.sum()
    var=weight@(b0[fit]**2)
    slope=(weight*b0[fit])@out[fit]/var
    out-=b0[:,None]*slope
    scale=np.sqrt(var/(weight@(out[fit,0]**2)))
    out*=scale
    cal0=assess(b[cal],f[cal],i[cal],y[cal])
    path={}
    for j,k in enumerate(names):
        values=[float((assess((b[cal].astype('f8')+w*out[cal,j]).astype('f4'),f[cal],i[cal],y[cal])['ndcg']-cal0['ndcg']).mean()) for w in GRID]
        path[k]=dict(weight=GRID[int(np.argmax(values))],curve=values,slope=float(slope[j]))
    judge=official_scorer()
    waves={}
    for name,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[mask],i[mask],y[mask]
        parent=assess(b[mask],ff,ii,yy,judge)
        waves[name]=dict(feeds=len(parent['ndcg']),base=float(parent['ndcg'].mean()),arms={})
        refs={}
        for j,k in enumerate(names):
            results={}
            for variant,w in [('calibrated',path[k]['weight']),('equal',path['real']['weight']),('fixed',1/16)]:
                pred=(b[mask].astype('f8')+w*out[mask,j]).astype('f4')
                ev=assess(pred,ff,ii,yy,judge if variant=='calibrated' else None)
                results[variant]=compare(ev,parent,yy)
                if variant=='equal': refs[k]=ev
            waves[name]['arms'][k]=results
        waves[name]['real_controls']={ctl:compare(refs['real'],refs[ctl],yy) for ctl in ('ordinary','sham')}
    np.savez(WORK/'transfer.npz',names=np.asarray(names),weights=co,scale=scale,slope=slope,full_val_delta=out.astype('f4'))
    return dict(calibration=path,scale=float(scale),waves=waves)


def main():
    src=load_source()
    weights,fit=train(src)
    write('fit',fit)
    write('held',source_held(src,weights))
    results=full(weights)
    write('official',results)
    print([(k,v['arms']['real']['calibrated']['delta']) for k,v in results['waves'].items()])


if __name__=='__main__':
    main()
