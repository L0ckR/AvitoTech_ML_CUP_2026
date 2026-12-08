"""Early-only residual calibration and paired official plus PL expected metrics."""
import json

import numpy as np

from .method import FACTORS, GRID, HERE, SEEDS, WORK, getlib, policy, save, segment_indices
from ...target_guided_updates.evaluate import assess, compare, official_scorer


def scores(base,correction,alpha):
    if alpha==0:return base
    return (base.astype('f8')+alpha*correction).astype('f4')


def evaluate():
    with np.load(WORK/'data.npz') as archive:d={k:archive[k] for k in archive.files}
    f,i,y,b=(d[k] for k in ('f','i','y','b'))
    lib=getlib();judge=official_scorer()
    keys=f[d['off'][:-1]];sigma=json.loads((HERE/'data.json').read_text())['score_rms']
    pools={}
    for tag in ('fit','cal','early','late'):
        groups=np.flatnonzero(d[tag])
        rows,off=segment_indices(d['off'],groups)
        pools[tag]=(rows,off,keys[groups])
    bc=pools['cal'][0]; cal_base=assess(b[bc],f[bc],i[bc],y[bc])
    out={'base_cal':float(cal_base['ndcg'].mean()),'temps':{}}
    def nd(rows,score,verify=False):
        return assess(score,f[rows],i[rows],y[rows],judge if verify else None)
    for t,factor in enumerate(FACTORS):
        tau=sigma*factor;outs={'tau':tau,'arms':{},'waves':{}}
        corrections={kind:np.stack([np.load(WORK/f'{kind}-t{t}-{s}.npy') for s in SEEDS]) for kind in ('pl','listnet')}
        avg={k:v.astype('f8').mean(0) for k,v in corrections.items()}
        for kind in corrections:
            grid=[]
            for a in GRID:
                new=nd(bc,scores(b[bc],avg[kind][bc],a))
                grid.append(float(np.mean(new['ndcg']-cal_base['ndcg'])))
            outs['arms'][kind]={'alpha':GRID[int(np.argmax(grid))],'cal_grid_delta':grid}
        weights={k:outs['arms'][k]['alpha'] for k in ('pl','listnet')}
        for wave,(rows,off,ids) in pools.items():
            ff,yy,bb=f[rows],y[rows],b[rows]
            ref=nd(rows,bb,wave in ('early','late'))
            variants={'pl':('pl',weights['pl']),'listnet':('listnet',weights['listnet']),
                 'listnet_at_pl_dose':('listnet',weights['pl']),'pl_unit':('pl',1.),'listnet_unit':('listnet',1.)}
            paired={}; details={}; logits={}
            def score_once(kind,alpha,deltas):
                return scores(bb,deltas[rows],alpha)
            for name,(kind,alpha) in variants.items():
                score=score_once(kind,alpha,avg[kind]);logits[name]=score
                new=nd(rows,score,wave in ('early','late') and name in ('pl','listnet'))
                paired[name]=new
                vals=compare(new,ref,yy); vals['ndcg']=float(np.mean(new['ndcg']));vals['alpha']=alpha
                vals['per_seed_delta']={}
                if name in ('pl','listnet','pl_unit','listnet_unit'):
                    for j,seed in enumerate(SEEDS):
                        q=nd(rows,score_once(kind,alpha,corrections[kind][j]))
                        vals['per_seed_delta'][str(seed)]=float(np.mean(q['ndcg']-ref['ndcg']))
                details[name]=vals
            pairs={name:compare(paired['pl'],paired[name],yy) for name in ('listnet','listnet_at_pl_dose')}
            pairs['units']=compare(paired['pl_unit'],paired['listnet_unit'],yy)
            # Common random numbers by group and four independent antithetic batches.
            # Retain actual Monte Carlo error of the *paired* difference, not sampling variability of users.
            uniq={('base',0):bb}
            for name,(kind,alpha) in variants.items():
                if alpha and (kind,alpha) not in uniq:uniq[kind,alpha]=logits[name]
            values={tag:[] for tag in uniq}
            for run in range(4):
                for tag,logit in uniq.items():
                    reward,_=policy(lib,logit,yy,off,ids,tau,702119+run,16)
                    values[tag].append(float(reward.mean()))
            smoothed={}
            base_mc=np.array(values['base',0])
            for name,(kind,alpha) in variants.items():
                cur=np.array(values[kind,alpha] if alpha else base_mc)
                change=cur-base_mc
                smoothed[name]=dict(expectation=float(cur.mean()),improvement=float(change.mean()),monte_carlo_se=float(change.std(ddof=1)/2))
            outs['waves'][wave]=dict(feeds=len(ids),rows=len(yy),base_ndcg=float(ref['ndcg'].mean()),
                expected_base=float(base_mc.mean()),expected_base_se=float(base_mc.std(ddof=1)/2),arms=details,
                comparisons=pairs,expected_policy=smoothed)
        out['temps'][str(factor)]=outs
        save('metrics.json',out)
        print(f'factor {factor} {weights}',[(k,v['arms']['pl']['delta'],v['arms']['listnet']['delta']) for k,v in outs['waves'].items()],flush=True)


if __name__=='__main__':evaluate()
