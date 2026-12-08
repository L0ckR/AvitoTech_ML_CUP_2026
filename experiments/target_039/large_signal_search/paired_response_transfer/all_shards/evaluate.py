import argparse
import json
import numpy as np
from .prepare import HERE,WORK
from ...organic_choices.evaluate import baselines
from ...full_list_sampling.evaluate import key_check
from ...all_shards_boost.evaluate import measure
from ...choice_expert.evaluate import FIT_END,TUNE_END,ranked_metrics
from ...cross_category_audience.evaluate import combine
from ...exact_covisits.recent.release import arrays,apply,HERE as COV
from ...revisit_duels.evaluate import movement


def main(adapted):
    d,fit,_,archive,_=baselines();key_check(d,'val')
    f,i,t,y=[d[k].to_numpy() for k in ('feed_id','item_id','timestamp','target')]
    cutoff=json.loads((HERE/'sources.json').read_text())['cutoff']
    calib=fit&(t>=cutoff)
    key,old,new=arrays('val')
    assert key.cast(d.select('feed_id','item_id').schema).equals(d.select('feed_id','item_id'))
    base=apply(archive['choice_release'],old,new,f,json.loads((COV/'submission.json').read_text())['calibration'])
    suffix='-adapted' if adapted else ''
    single={s:{k:np.load(WORK/f'{k}-{s}{suffix}-val.npy') for k in ('ordinary','weighted','shuffled')} for s in (42,666)}
    mean={k:(single[42][k].astype(float)*.5+single[666][k]*.5).astype('f4') for k in single[42]}
    shift=np.load(WORK/'odds-shift.npy')
    items={k:[v] for k,v in mean.items()}
    items.update(ordinary_and_shift=[mean['ordinary'],shift],
             ordinary_and_weighted=[mean['ordinary'],mean['weighted']-mean['ordinary']],
             ordinary_and_shuffled=[mean['ordinary'],mean['shuffled']-mean['ordinary']])
    sc={};coef={}
    for k,v in items.items():sc[k],coef[k]=combine(base.astype(float),v,y,calib,f)
    waves=measure(d,base,sc)
    for w,ok in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        row=waves[w];row['native']={}
        for seed,scores in {42:single[42],666:single[666],'mean':mean}.items():
            row['native'][str(seed)]={k:float(ranked_metrics(v[ok],f[ok],i[ok],y[ok])[0].mean()) for k,v in scores.items()}
        row['weighted_vs']={k:movement(sc['weighted'],v,f,i,y,ok) for k,v in
                         [('best',base),('ordinary',sc['ordinary']),('shuffled',sc['shuffled'])]}
        print(w,row['native']['mean'],row['weighted_vs'],flush=True)
    (HERE/('adapted-results.json' if adapted else 'results.json')).write_text(json.dumps(dict(calibration=coef,waves=waves),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--adapted',action='store_true');main(p.parse_args().adapted)
