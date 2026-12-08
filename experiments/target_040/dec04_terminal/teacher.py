"""Learn a matched preference correction with a frozen FDX teacher offset."""
import json
from pathlib import Path
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
import polars as pl
from ..fdx_pilot import blend, verify
from ..fdx_pilot.train import training_indices
from ..dec04_exposure import fit
from ..dec04_stack import scores
from .run import conditional,PARAMS,z
from .scale import OUT,SETTINGS

SCALE=max(SETTINGS)
FOLDERS={'small':'fdx-20pct','full':'fdx-pilot-all'}
STEPS=[60,180,360]


def normalize(s,sizes):
    off=np.cumsum(sizes)-sizes
    f=np.repeat(np.arange(len(sizes)),sizes)
    mu=np.add.reduceat(s.astype('d'),off)/sizes; c=s-mu[f]
    return (c/np.maximum(np.sqrt(np.add.reduceat(c*c,off)/sizes)[f],1e-8)).astype('f')


def extra_columns(xs,teachers):
    a,b=teachers
    avg=.5*(a+b)
    return np.column_stack((xs,a,b,np.abs(a-b))).astype('f',copy=False),avg


def source_teachers(which):
    area=OUT/str(SCALE)
    name=FOLDERS[which]
    tab=pl.read_parquet(blend.FLAT/'train/feeds.parquet',columns=['M','cand_off'])
    ids=np.load(area/'source-ids.npy');selected=np.load(area/'selected-rows.npy')
    sizes=tab['M'].to_numpy().astype('i8'); co=tab['cand_off'].to_numpy().astype('i8')
    n=sizes[ids]; gaps=np.cumsum(n)-n; small_f=np.repeat(np.arange(SCALE),n)
    rows=co[ids][small_f]+np.arange(n.sum())-gaps[small_f]
    take=np.searchsorted(rows,selected);np.testing.assert_array_equal(rows[take],selected)
    if which=='small':
        cohort=training_indices(len(tab),630242,20261202)
        ix=np.searchsorted(cohort,ids)
        np.testing.assert_array_equal(ids,cohort[ix])
        c_co=np.cumsum(sizes[cohort])-sizes[cohort]
        mapped=c_co[ix][small_f]+np.arange(n.sum())-gaps[small_f]
        total=int(sizes[cohort].sum())
    else:
        mapped=rows;total=int(sizes.sum())
    teachers=[]
    for parent in ['baseline','teacher']:
        original=np.load(blend.CACHE/name/f'{parent}-train.npy',mmap_mode='r')
        assert len(original)==total and original.dtype==np.float32
        teachers.append(normalize(original[mapped],n)[take])
    return teachers


def train(which):
    area=OUT/str(SCALE)
    teachers=source_teachers(which)
    info=json.loads((fit.OUT/'train/info.json').read_text())
    x=fit.prepare_x(np.load(area/'input.npy',mmap_mode='r'),info)
    xs,base=extra_columns(x,teachers);del x,teachers
    groups=dict(np.load(area/'hybrid-groups.npz')); ind=groups['indices'];offset=base[ind]
    ds=lgb.Dataset(xs[ind],feature_name=info['features']+['first_teacher','second_teacher','teacher_abs_disagreement'],
                   label=groups['y'],weight=np.repeat(groups['w'],groups['sizes']),group=groups['sizes'],init_score=offset)
    checked=[False]
    def objective(pred,dataset):
        if not checked[0]:
            np.testing.assert_allclose(pred,offset,atol=1e-6,rtol=0);checked[0]=True
        return conditional(pred,dataset)
    m=lgb.train(dict(PARAMS,objective=objective),ds,num_boost_round=max(STEPS))
    assert checked[0]
    m.save_model(str(area/f'{which}-offset.lgb'))
    print('trained offset',which,flush=True)


def evaluate(which):
    area=OUT/str(SCALE); name=FOLDERS[which]
    model=lgb.Booster(model_file=str(area/f'{which}-offset.lgb'))
    result={}
    for split in ['val','test']:
        t,r,k=blend.load_split(blend.FLAT,split,scores.ALIGN[split]); sizes=t['M'].to_numpy().astype('i8')
        x,info,_=fit.matrix(split); x=fit.prepare_x(x,info)
        ts=[normalize(np.load(blend.CACHE/name/f'{p}-{split}.npy'),sizes) for p in ['baseline','teacher']]
        xs,tbase=extra_columns(x,ts); del x
        fdx=normalize(np.load(blend.CACHE/name/f'fdx-{split}.npy'),sizes)
        anchor=.7*fdx+.3*tbase
        stack=normalize(np.load(scores.OUT/f'residual-{split}.npy'),sizes)
        anchors={'teachers':tbase,'trio':anchor}
        if which=='full':anchors['stack']=stack
        if split=='val':
            labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),t,r,k)
            y=labels['target'].to_numpy();masks=blend.wave_masks(t); e=masks['early']; er=e[r]
            ones=np.ones(e.sum(),bool); early=t.filter(e)
            grids={a:{} for a in anchors}
            for steps in STEPS:
                delta=model.predict(xs[er],num_iteration=steps,num_threads=3).astype('f')
                for an,base in anchors.items():
                    for w in [0,.125,.25,.5,1.0,1.5]:
                        p=base[er]+w*delta
                        grids[an][steps,w]=float(scores.pack(p,y[er],early,ones).mean())
            selected={a:max(g,key=g.get) for a,g in grids.items()}
        for an,base in anchors.items():
            steps,w=selected[an]
            delta=model.predict(xs,num_iteration=steps,num_threads=3).astype('f')
            p=base+w*delta
            np.save(area/f'{which}-{an}-{split}.npy',p)
            if split=='val':
                waves,sig=scores.official_report(labels,p,t,r,masks)
                ctrl,_=scores.official_report(labels,base,t,r,masks)
                v=scores.pack(p,y,t,masks['all']);b=scores.pack(base,y,t,masks['all'])
                pair={wave:blend.pair(v[mask],b[mask],t['user_id'].to_numpy()[mask],t['feed_id'].to_numpy()[mask])
                      for wave,mask in masks.items()}
                result[an]=dict(select=selected[an],grid={str(q):a for q,a in grids[an].items()},waves=waves,control=ctrl,paired=pair,scorer=sig)
                print(which,an,selected[an],waves,flush=True)
            else:
                result[an]['test']=blend.serialize_submission(area/f'{which}-{an}-submission.parquet',p,k,blend.TEMPLATE)
        del xs
    res=dict(train_feeds=SCALE,source='selected 131072 inside bounded panel; frozen teacher logits: '+name,
             sample_sha=json.loads((area/'sample.json').read_text())['source_fidx_sha256'],anchors=result)
    for p in [area/f'{which}-teacher.json',Path(__file__).parent/f'{which}-teacher.json']:p.write_text(json.dumps(res,indent=2)+'\n')

if __name__=='__main__':
    for w in ['full','small']:
        train(w);evaluate(w)
