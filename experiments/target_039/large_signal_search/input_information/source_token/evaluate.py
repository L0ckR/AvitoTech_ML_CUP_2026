"""Freeze training-only parameters and an earlier calibration before judging external waves."""
import json
import numpy as np
import polars as pl

from .train import HERE, WORK, ARMS
from ...production_budget_audit.evaluation.score import inputs, assess, compare, map_to_archive, official_scorer

GRID = [0., .25, .5, 1.]


def main():
    f,i,y,b,archive,waves = inputs()
    key=pl.read_parquet(WORK/'val/keys.parquet')
    np.testing.assert_array_equal(f,key['feed_id'])
    np.testing.assert_array_equal(i,key['item_id'])
    read=lambda k:np.load(WORK/'val'/(k+'.npy')).astype('f8')
    native=read('native')
    raw={k:read(k)-native for k in (*ARMS,'one_real_swapped','two_real_swapped')}
    def calc(k,m,dose):
        return (b[m].astype('f8') + raw[k][m]*dose).astype('f4')
    m=waves['cal']
    cal={}
    weights={}
    for k in ARMS:
        cal[k]=[float(assess(calc(k,m,w),f[m],i[m],y[m])['ndcg'].mean()) for w in GRID]
        weights[k]=GRID[np.argmax(cal[k])]
    (HERE/'calibration.json').write_text(json.dumps(dict(weights=weights,grid=GRID,ndcg=cal),indent=2)+'\n')
    judge=official_scorer()
    output={}
    for phase,m in waves.items():
        ff,ii,yy,bb = f[m], i[m], y[m], b[m]
        def evaluate(score):
            return assess(score,ff,ii,yy,judge)
        base=evaluate(bb)
        results={}
        for name in ('one','two'):
            r=name+'_real'
            s=name+'_sham'
            arm={}
            for label,dose in [('selected',weights[r]),('native_unit',1.),('half',.5)]:
                true=evaluate(calc(r,m,dose))
                sham=evaluate(calc(s,m,dose))
                swap=evaluate(calc(r+'_swapped',m,dose))
                arm[label]=dict(dose=dose,ndcg=float(true['ndcg'].mean()),to_base=compare(true,base,yy),
                                to_equal_sham=compare(true,sham,yy),to_same_token_swapped=compare(true,swap,yy),
                                sham_to_base=compare(sham,base,yy),same_token_swapped_to_base=compare(swap,base,yy))
            ar=archive[m]
            def one_seed(k):
                v=map_to_archive((ar.astype('f8')+raw[k][m]).astype('f4'),ar,ff,ii)
                return evaluate((bb.astype('f8')+(v.astype('f8')-ar)/3.).astype('f4'))
            real_one,sham_one=one_seed(r),one_seed(s)
            arm['archive_third']=dict(to_base=compare(real_one,base,yy),to_sham=compare(real_one,sham_one,yy))
            results[name]=arm
        output[phase]=dict(feeds=len(base['ndcg']),base=float(base['ndcg'].mean()),arms=results)
    (HERE/'results.json').write_text(json.dumps(output,indent=2)+'\n')
    print(weights,{p:{k:round(v['selected']['to_base']['delta'],7) for k,v in x['arms'].items()} for p,x in output.items()})


if __name__=='__main__':
    main()
