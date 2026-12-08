"""Hold exposure correction fixed and vary which rows provide supervision about user preference."""
import json
from pathlib import Path
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
from ..fdx_pilot import blend, verify
from ..dec04_stack import scores
from ..dec04_exposure import fit
from .run import D,source,z

ARGS=dict(objective='lambdarank',label_gain=[0,1], lambdarank_truncation_level=80,
          num_leaves=45,min_data_in_leaf=140,learning_rate=.065,max_bin=95,feature_fraction=.88,
          lambda_l2=4,num_threads=3,force_col_wise=True,verbosity=-1,seed=4837,deterministic=True)


def fit_censors(x,info,d):
    f=d['rows'];pos=d['pos'];y=d['y'];start=d['starts']
    # Use the same absolute-position offset and hyperparameters as the existing corrected model.
    base,_=fit.offsets(d['sizes'],d['p'],pos,y)
    max_positive=np.maximum.reduceat(np.where(y,pos,-1),start)[f]
    masks={'prefix':pos<=max_positive,'trim_ends':~(d['term']|d['suffix']),
           'interior_prefix':(pos<=max_positive)&~(d['term']|d['suffix'])}
    models={};proof={}
    for name,use in masks.items():
        cnt=np.add.reduceat(use.astype('i4'),start)
        positives=np.add.reduceat((use*y).astype('i4'),start)
        good=(cnt>=2)&(positives>0)&(positives<cnt)
        rows=use&good[f]
        ds=lgb.Dataset(x[rows],feature_name=info['features'],label=y[rows],group=cnt[good],init_score=base[rows])
        m=lgb.train(ARGS,ds,num_boost_round=180)
        models[name]=m
        m.save_model(str(D/f'{name}.lgb'))
        proof[name]={'rows':int(rows.sum()),'groups':int(good.sum()),'clicks':int(y[rows].sum())}
        print(name,proof[name],flush=True)
    return models,proof


def main():
    x,info,d,audit=source();models,proof=fit_censors(x,info,d);del x,d
    t,r,k=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),t,r,k)
    y=labels['target'].to_numpy();masks=blend.wave_masks(t); e=masks['early'];er=e[r];all_mask=masks['all']
    vx,vi,_=fit.matrix('val');vx=fit.prepare_x(vx,vi)
    corrected=z(np.load(fit.OUT/'corrected-val.npy'),t,r);fdx=z(np.load(scores.OUT/'residual-val.npy'),t,r)
    cache={};grid={};standalones={}
    for name,m in models.items():
        for it in (60,96,180):
            p=z(m.predict(vx,num_iteration=it,num_threads=3).astype('f'),t,r)
            cache[name,it]=p
            for w in [0,.25,.5,.75,1]:
                v=(1-w)*corrected[er]+w*p[er]
                grid[name,it,w]=float(scores.pack(v,y[er],t.filter(e),np.ones(e.sum(),bool)).mean())
    win=max(grid,key=grid.get);arm,it,w=win
    chosen=cache[arm,it]
    val=(1-w)*corrected+w*chosen
    for name in models:
        p=cache[name,it]
        standalones[name]={wave:float(scores.pack(p,y,t,mask).mean()) for wave,mask in masks.items()}
    secondary={u:float(scores.pack((1-u)*fdx+u*val,y,t,e).mean()) for u in [0,.0625,.125,.25,.5]}
    u=max(secondary,key=secondary.get)
    strongval=(1-u)*fdx+u*val
    for name,p in [('censor',val),('censor-standalone',chosen),('censor-strong',strongval)]:
        np.save(D/f'{name}-val.npy',p)
    official,sig=scores.official_report(labels,val,t,r,masks)
    raw,_=scores.official_report(labels,corrected,t,r,masks)
    strong,_=scores.official_report(labels,strongval,t,r,masks)
    cf=scores.pack(corrected,y,t,all_mask); vf=scores.pack(val,y,t,all_mask)
    pair={wave:blend.pair(vf[mask],cf[mask],t['user_id'].to_numpy()[mask],t['feed_id'].to_numpy()[mask]) for wave,mask in masks.items()}
    del vx,cache
    t,r,k=blend.load_split(blend.FLAT,'test',scores.ALIGN['test'])
    tx,ti,_=fit.matrix('test');tx=fit.prepare_x(tx,ti)
    p=z(models[arm].predict(tx,num_iteration=it,num_threads=3).astype('f'),t,r)
    corrected=z(np.load(fit.OUT/'corrected-test.npy'),t,r);fdx=z(np.load(scores.OUT/'residual-test.npy'),t,r)
    test=(1-w)*corrected+w*p; strongtest=(1-u)*fdx+u*test
    for name,s in [('censor',test),('censor-standalone',p),('censor-strong',strongtest)]:np.save(D/f'{name}-test.npy',s)
    rec=blend.serialize_submission(D/'censor-submission.parquet',test,k,blend.TEMPLATE)
    res=dict(source_sha=audit['source_sha256'],proof=proof,selected=win,grid={str(k):v for k,v in grid.items()},waves=official,
             corrected=raw,paired=pair,standalones_at_selected_round=standalones,secondary=dict(weight=u,early=secondary,waves=strong),official_sha=sig,test=rec)
    for path in [D/'censor.json',Path(__file__).parent/'censor.json']:path.write_text(json.dumps(res,indent=2)+'\n')
    print(win,official,flush=True)

if __name__=='__main__':main()
