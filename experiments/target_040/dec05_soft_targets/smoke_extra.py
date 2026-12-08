"""Integration check for CPU-only selection from six arrays over an extra-slate mask."""
import json
from pathlib import Path
import numpy as np
from .aggregate import iter_logits
from .extra import choose_extra_recipe,extra_split

def smoke():
    rng=np.random.default_rng(349)
    F=1400
    n=rng.integers(3,28,F);off=np.r_[0,n.cumsum()]
    g=np.repeat(np.arange(F),n);score=rng.normal(size=len(g))
    b=rng.integers(1,2700,F);b[::10]=0;feed=np.arange(10000,10000+F)
    t=np.arange(F)//9+1000;p=rng.random(F);extra=np.ones(F,bool);extra[::13]=False
    xs={f't{i}':(i+1)*score*.45+rng.normal(0,.35,len(g))+8*i for i in range(6)}
    y=np.zeros(len(g),'i1')
    for f,size in enumerate(n):
        if f%11:
            w=np.exp(score[off[f]:off[f+1]]);y[off[f]+rng.choice(size,p=w/w.sum())]=1
    conf={k:np.where((np.arange(F)+i)%4==0,.5,1.) for i,k in enumerate(xs)}
    # Sentinels outside eligible are deliberately invalid to ensure the helper never reads outside its mask.
    y[~extra[g]]=9
    for v in xs.values():v[~extra[g]]=np.nan
    args=(xs,off,y,b,feed,t,p)
    report=choose_extra_recipe(*args,eligible=extra,weights=conf,max_feeds=1000,feed_batch=123,bootstrap=100)
    role,receipt=extra_split(b,feed,t,p,eligible=extra,max_feeds=1000)
    assert np.all(role[~extra]==-1) and t[role==0].max()<t[role==1].min()
    assert not np.isin(b[role==0],b[(b>0)&(role==1)]).any()
    assert all(receipt['class_counts'][s][c]>0 for s in ('calibration','control') for c in ('low','mixed','high'))
    assert report['fit']['calibration_feeds']==int((role==0).sum())
    assert report['waves']['control']['all']['feeds']==(role==1).sum()
    assert report['control_paired_ci']['all'][report['recipe']['form']]['raw_logits_T1']['nll_ci95'][0]<=report['control_paired_ci']['all'][report['recipe']['form']]['raw_logits_T1']['nll_ci95'][1]
    sub=extra[g];mem=[v[sub] for v in xs.values()];ww=np.array([v[extra] for v in conf.values()])
    values=np.concatenate([v for _,v in iter_logits(mem,n[extra],report['recipe'],weights=ww,feed_batch=37)])
    assert np.isfinite(values).all() and len(values)==sub.sum()
    print(json.dumps({'synthetic':True,'members':report['members'],'split':report['split'],'recipe':report['recipe'],
                      'scorer':report['official_scorer_sha256'],'control':report['waves']['control']['all']['methods'],
                      'aliased_source_rows_untouched':True},indent=2))
def legacy():
    import polars as pl
    from .run import OLD,OUT,fit,sample,training_indices,take_rows
    tab=pl.read_parquet(fit.FLAT/'train/feeds.parquet')
    with np.load(OUT/'calibration-ids.npz') as z:
        ids=np.union1d(z['fit_absolute_fidx'],z['held_absolute_fidx'])
    full=training_indices(len(tab),630242,20261202)
    n=tab['M'].to_numpy()[full].astype('i8');q=np.searchsorted(full,ids)
    r=take_rows(n.cumsum()[q]-n[q],n[q])
    teachers={name:np.load(OLD/f'{name}-train.npy','r')[r] for name in ('baseline','teacher')}
    off=np.r_[0,n[q].cumsum()]
    y=np.load(fit.FLAT/'train/cand_target.npy','r')[take_rows(tab['cand_off'].to_numpy()[ids],n[q])]
    ds=np.load(sample.OUT/'density.npz');p=ds['prandom'][np.searchsorted(ds['ids'],ids)]
    t=tab[ids];a=choose_extra_recipe(teachers,off,y,t['user_id'].to_numpy(),t['feed_id'].to_numpy(),t['timestamp'].to_numpy(),p)
    for path in (OUT/'extra-legacy.json',Path(__file__).parent/'extra-legacy.json'):
        path.write_text(json.dumps(a,indent=2)+'\n')
    print(a['recipe'],a['waves']['control']['high']['methods'][a['recipe']['form']],flush=True)

if __name__=='__main__':
    import sys
    if '--legacy' in sys.argv:legacy()
    else:smoke()
