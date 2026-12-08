"""Measure future activity as train-only graded relevance, holding the source slates fixed."""
import json
import lightgbm as lgb
import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_item_embeddings
from avito_ranker.features.store import load_input
from avito_ranker.model.config import load_recipe
from avito_ranker.metrics import ndcg_per_feed
from .. import validation
from ..dec04_ensemble.mixer import HOST
from ..dec04_exposure.fit import offsets
from ..dec04_signal.competition import load
from ..fdx_pilot.blend import FLAT
from .labels import OUT

ARMS=('click','delayed','shuffled')
ROUNDS=(48,96,144)
GAINS=(0., .35, 1., 1.65)


def features(split, ids):
    path = OUT/f'{split}-x.npy'
    if path.exists():
        return np.load(path, mmap_mode='r')
    table = pl.read_parquet(FLAT/split/'feeds.parquet')
    co, n, ho, nh = [table[k].to_numpy().astype('i8') for k in ('cand_off', 'M', 'hist_off', 'H')]
    sizes = n[ids]
    off = sizes.cumsum()-sizes
    g = np.repeat(np.arange(len(ids)), sizes)
    rows = np.arange(len(g))+(co[ids]-off)[g]
    context = [c.file for c in load_recipe('full').view.columns if c.file.startswith('ctx_')]
    x = np.empty((len(rows), 10+len(context)+9), 'f4')
    for j in range(5):
        val = load(split, f'cand_f{j+1}')[rows].astype('f4')
        x[:, j] = val
        centered = val-(np.add.reduceat(val.astype('f8'),off)/sizes)[g]
        x[:, 5+j] = centered/(np.sqrt(np.add.reduceat(centered**2,off)/sizes).clip(1.e-5))[g]
    for j, name in enumerate(context):
        x[:, 10+j] = load_input(split, name)[rows]
    ci, cc, hi, hc, u = [load(split,k) for k in ('cand_emb_idx','cand_category_id','hist_emb_idx','hist_category_id','user_emb')]
    emb = read_item_embeddings(split)
    for k,i in enumerate(ids):
        row = slice(co[i],co[i]+n[i])
        hist = slice(ho[i],ho[i]+min(32,nh[i]))
        c,h = ci[row],hi[hist]
        xsub = x[off[k]:off[k]+sizes[k],10+len(context):]
        xsub[:,0],xsub[:,1],xsub[:,2] = cc[row], np.log1p(n[i]), np.log1p(nh[i])
        cv = emb[np.maximum(0,c)].astype('f4')
        cv[c<0]=0
        length = np.linalg.norm(cv,axis=1)
        xsub[:,3]=np.log1p(length)
        cv/=np.maximum(1.,length)[:,None]
        usr=u[i].astype('f4')
        xsub[:,4]=cv@(usr/max(1.,np.linalg.norm(usr)))
        xsub[:,5:]=0.
        valid=h>=0
        if valid.any():
            hv=emb[h[valid]].astype('f4')
            hv/=np.maximum(1.,np.linalg.norm(hv,axis=1))[:,None]
            sim=cv@hv.T
            xsub[:,5]=sim.max(1)
            xsub[:,6]=sim[:, :4].max(1)
            xsub[:,7]=sim.mean(1)
            xsub[:,8]=np.where(cc[row,None]==hc[hist][valid][None,:],sim,-1.).max(1)
    # Native context channels are undefined for missing embeddings or event groups.
    # LightGBM learns their missing-value direction from the same source observations.
    if np.isinf(x).any() or not np.isfinite(x[:,:10]).all() or not np.isfinite(x[:,10+len(context):]).all():
        raise ValueError(f'Invalid pre-impression features for {split}')
    tmp=OUT/f'{split}-x.tmp.npy'
    np.save(tmp,x)
    tmp.replace(path)
    print('features',split,x.shape,flush=True)
    return x


def prepare_targets(dat, cat, pos):
    y=dat['click'].astype('i4')
    late=dat['seen']>0
    qualified=(dat['deep']>0)|(dat['seen']>=2)
    grade=np.where(y>0, 2+qualified, np.where(late,1,0)).astype('i4')
    # Preserve grade frequencies within initial label, category and display-depth band.
    bucket=1000*y+10*cat.astype('i4')+np.digitize(pos,[3,10,30,75,150])
    rng=np.random.default_rng(120512)
    shuffled=grade.copy()
    for b in np.unique(bucket):
        r=np.flatnonzero(bucket==b)
        shuffled[r]=rng.permutation(grade[r])
    assert np.array_equal(np.bincount(grade),np.bincount(shuffled))
    return dict(click=2*y, delayed=grade, shuffled=shuffled)


def run():
    with np.load(OUT/'labels.npz') as raw:
        dat=dict(raw)
    ids=dat['ids'];n=dat['sizes']
    table=pl.read_parquet(FLAT/'train/feeds.parquet')
    co=table['cand_off'].to_numpy()[ids]
    rows=np.arange(n.sum())+np.repeat(co-(n.cumsum()-n),n)
    pos=load('train','cand_pos')[rows]
    cat=load('train','cand_category_id')[rows]
    x=features('train',ids)
    y=prepare_targets(dat,cat,pos)
    with np.load(HOST/'dec04_native/panel-context-gaps.npz') as s:
        ix=np.searchsorted(s['roster'],ids)
        np.testing.assert_array_equal(s['roster'][ix],ids)
        p=s['prob'][ix]
    base,_=offsets(n,p,pos,dat['click'])
    for arm,grade in y.items():
        path=OUT/f'{arm}.lgb'
        if path.exists():
            continue
        ds=lgb.Dataset(x,label=grade,group=n,init_score=base)
        params=dict(objective='lambdarank',label_gain=list(GAINS),lambdarank_truncation_level=80,
            num_leaves=45,min_data_in_leaf=140,learning_rate=.065,max_bin=95,feature_fraction=.88,
            lambda_l2=4,num_threads=2,force_col_wise=True,verbosity=-1,seed=4837,deterministic=True)
        model=lgb.train(params,ds,num_boost_round=max(ROUNDS))
        model.save_model(str(OUT/f'{arm}.tmp'))
        (OUT/f'{arm}.tmp').replace(path)
        print('fit',arm,np.bincount(grade).tolist(),flush=True)
    steps={}
    for sname in ('val','test'):
        f=pl.read_parquet(FLAT/sname/'feeds.parquet')
        nn=f['M'].to_numpy()
        xv=features(sname,np.arange(len(f)))
        if sname=='val':
            ts=f['timestamp'].to_numpy()
            early=(ts>validation.FIT_END)&(ts<=validation.TUNE_END)
            use=np.repeat(early,nn)
            ne=nn[early]
            raw_y=load('val','cand_target')[use]
        for arm in ARMS:
            model=lgb.Booster(model_file=str(OUT/f'{arm}.lgb'))
            if sname=='val':
                curve={j:float(ndcg_per_feed(model.predict(xv[use],num_iteration=j,num_threads=2).astype('f4'),raw_y,ne.cumsum()-ne,ne).mean()) for j in ROUNDS}
                steps[arm]=max(curve,key=curve.get)
            v=model.predict(xv,num_iteration=steps[arm],num_threads=2).astype('f4')
            if not np.isfinite(v).all():
                raise ValueError('Nonfinite graded ranking')
            np.save(OUT/f'{arm}-{sname}.npy',v)
        print(sname,steps,flush=True)
    (OUT/'fit.json').write_text(json.dumps(dict(gains=GAINS,steps=steps),indent=2)+'\n')


if __name__=='__main__':
    run()
