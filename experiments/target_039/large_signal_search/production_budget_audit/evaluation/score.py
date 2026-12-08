"""Audit the prior intervention on one native r02 and as a component of the public submission."""
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from ....learner.fit import R02, OOF
from ...graph_tokens_full.evaluate import map_to_archive
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, compare, digest, official_scorer
from ...choice_expert.evaluate import components
from ..stage import WORK

HERE=Path(__file__).resolve().parent
SRC=WORK/'forward'
WAVES=('cal','early','late')


def inputs():
    d,b,_,_=make_baseline()
    f,i,y,t = [d[s] for s in ('f','i','y','t')]
    keys=pl.read_parquet(WORK/'val/keys.parquet')
    np.testing.assert_array_equal(keys['feed_id'],f)
    np.testing.assert_array_equal(keys['item_id'],i)
    archive=np.empty_like(b)
    for mask,file in ((t<=FIT_END,OOF/'oof_nn_seed-666.parquet'),(t>FIT_END,R02/'seed-666/validation_predictions.parquet')):
        src=pl.read_parquet(file).sort('feed_id','item_id')
        for k,v in [('feed_id',f),('item_id',i),('target',y)]:
            np.testing.assert_array_equal(src[k],v[mask])
        archive[mask]=src['score']
    masks=dict(cal=d['prior'],early=(t>FIT_END)&(t<=TUNE_END),late=t>TUNE_END)
    return f,i,y,b,archive,masks


def load(tag,expected):
    path=SRC/f'val-{tag}.npy'
    value=np.load(path,mmap_mode='r')
    assert value.shape==(expected,) and value.dtype==np.float32 and np.isfinite(value).all()
    return value


def panel_choice(members, feed, reference):
    start, size = components(feed)
    def softmax(score):
        v = np.exp(score.astype('f8') - np.repeat(np.maximum.reduceat(score,start),size))
        return v / np.repeat(np.add.reduceat(v,start),size)
    choices = np.zeros(len(feed),'f8')
    for panel in members:
        choices += softmax(panel) / len(members)
    np.testing.assert_allclose(np.add.reduceat(choices,start),1.,rtol=0,atol=1e-12)
    return (reference.astype('f8')+np.log(choices/softmax(reference))).astype('f4')


def evaluate(panel=False):
    f,i,y,b,archive,masks=inputs()
    original=load('native',len(f))
    arms=['real8','real64','real512','sham512']
    source={a:load(a,len(f)) for a in arms}
    if panel:
        members=[source['real8']]+[load('panel'+str(j),len(f)) for j in range(1,8)]
        source['panel_mean']=np.mean(members,axis=0,dtype='f8').astype('f4')
        source['panel_probability']=panel_choice(members,f,original)
    figures={}
    for k,p in [('zero',original),*source.items()]:
        # Both raw predictions used the same implementation, batching and device.
        new=(archive.astype('f8')+(p.astype('f8')-original)).astype('f4')
        relative=map_to_archive(new,archive,f,i).astype('f8')-archive
        if k=='zero':
            np.testing.assert_array_equal(new,archive)
            np.testing.assert_array_equal(relative,np.zeros_like(relative))
        figures[k]=(new,relative/3.)
    choices=(0,.5,1.,3.)
    m=masks['cal']
    static={}
    for name,(_,delta) in figures.items():
        static[name]={}
        for weight in choices:
            proposed=(b[m].astype('f8')+weight*delta[m]).astype('f4')
            static[name][weight]=float(assess(proposed,f[m],i[m],y[m])['ndcg'].mean())
    weight=max(choices,key=static['real512'].get)
    chosen_panel=max(choices,key=static['panel_mean'].get) if panel else None
    judge=official_scorer()
    table={}
    for name,m in masks.items():
        yy,ff,ii=y[m],f[m],i[m]
        result={'seed':{},'base':{},'contrasts':{}}
        parent=assess(b[m],ff,ii,yy,judge)
        single=assess(archive[m],ff,ii,yy,judge)
        fixed={}; calibrated={}; best=parent['ndcg'].copy()
        for arm,(new,correct) in figures.items():
            native=assess(new[m],ff,ii,yy,judge)
            fixed[arm]=assess((b[m].astype('f8')+correct[m]).astype('f4'),ff,ii,yy,judge)
            calibrated[arm]=assess((b[m].astype('f8')+weight*correct[m]).astype('f4'),ff,ii,yy,judge)
            best=np.maximum(best,fixed[arm]['ndcg'])
            result['seed'][arm]=dict(ndcg=native['summary']['ndcg'],**compare(native,single,yy))
            result['base'][arm]=dict(fixed=compare(fixed[arm],parent,yy),selected=compare(calibrated[arm],parent,yy))
        for other in ('real8','real64','sham512'):
            result['contrasts']['512_to_'+other]=dict(fixed=compare(fixed['real512'],fixed[other],yy),selected=compare(calibrated['real512'],calibrated[other],yy))
        if panel:
            result['contrasts']['panels_to_64']=compare(fixed['panel_mean'],fixed['real64'],yy)
            result['contrasts']['panel_probability_to_mean']=compare(fixed['panel_probability'],fixed['panel_mean'],yy)
            q=(b[m].astype('f8')+chosen_panel*figures['panel_mean'][1][m]).astype('f4')
            result['panel_selected']=compare(assess(q,ff,ii,yy,judge),parent,yy)
        result.update(feeds=len(best),rows=len(yy),public=parent['summary']['ndcg'],seed_baseline=single['summary']['ndcg'],
                      upper_bound_for_fixed_candidates=float((best-parent['ndcg']).mean()))
        table[name]=result
        print(name,result['base']['real512']['fixed']['delta'],result['base']['real512']['selected']['delta'],flush=True)
    receipt=dict(selected_weight=weight,panel_selected_weight=chosen_panel,calibration=static,
                 native_to_archive_max_error=float(np.max(np.abs(original-archive))),
                 archive_sha={str(p):digest(p) for p in (OOF/'oof_nn_seed-666.parquet',R02/'seed-666/validation_predictions.parquet')},
                 waves=table)
    out=HERE/('panels.json' if panel else 'summary.json')
    out.write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--panels', action='store_true')
    evaluate(parser.parse_args().panels)
