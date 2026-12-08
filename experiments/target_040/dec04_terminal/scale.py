"""Scale matched source preference to nested 32K and 131K slates on the bounded detector."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
import polars as pl
from ..fdx_pilot import blend, verify
from ..fdx_pilot.train import training_indices
from ..dec04_exposure import fit, matrix
from ..dec04_stack import scores
from .run import D,matches,conditional,PARAMS,z

OUT=D/'scaled'
SETTINGS=[32768,131072]
ROUNDS=[96,240,450]
PANEL=fit.OUT.parent/'dec04_native/panel-context-gaps.npz'


def fp(a):
    return hashlib.sha256(np.asarray(a,'<i8')).hexdigest()


def raw(name):
    return np.load(blend.FLAT/'train'/f'{name}.npy',mmap_mode='r')


def choose(table):
    p=np.load(PANEL)
    np.testing.assert_array_equal(p['roster'],training_indices(len(table),630242,20261202)[:630241])
    # Draw once without replacement so the small cohort is fully contained in the large one.
    fixed=np.random.default_rng(433008).permutation(p['adapted'])[:max(SETTINGS)]
    result={}
    eval_users=np.unique(np.concatenate([pl.read_parquet(blend.FLAT/s/'feeds.parquet',columns=['user_id'])['user_id'].to_numpy() for s in ('val','test')]))
    for n in SETTINGS:
        loc=np.sort(fixed[:n]);ids=p['roster'][loc]
        assert len(np.unique(ids))==n and not np.isin(table['user_id'].to_numpy()[ids],eval_users[eval_users>0]).any()
        result[n]=(ids,p['prob'][loc])
    return result


def pack_groups(table, ids, prob,n):
    matrix_root=OUT/str(n);matrix_root.mkdir(exist_ok=True,parents=True)
    pack=table[ids]; starts0=pack['cand_off'].to_numpy().astype('i8');sizes=pack['M'].to_numpy().astype('i8')
    starts=np.cumsum(sizes)-sizes; f=np.repeat(np.arange(len(ids)),sizes)
    rows=starts0[f]+(np.arange(len(f))-starts[f])
    y=raw('cand_target')[rows];pos=raw('cand_pos')[rows].astype('i4')
    mx=np.maximum.reduceat(pos,starts);delta=mx[f]-pos;short=mx[f]<30
    d=dict(y=y,rows=f,starts=starts,sizes=sizes,p=prob,user=pack['user_id'].to_numpy(),pos=pos,mx=mx,delta=delta,
           term=(short&(delta==2))|(~short&(delta==0))|((mx[f]==30)&(delta==2)),suffix=short&(delta<2),
           yfeed=np.add.reduceat(y.astype('i4'),starts))
    sets,types,levels=matches(d)
    selected={}
    for name in ['hybrid','local']:
        g=sets[name];indices=np.concatenate(g);sz=np.array([len(q) for q in g],dtype='i4')
        npos=d['yfeed'][f[np.array([q[0] for q in g])]]
        dcg=(1/np.log2(2+np.arange(int(npos.max())))).cumsum()
        weight=(1/dcg[npos-1]).astype('f')
        selected[name]=(rows[indices],sz,weight,y[indices])
    selected_rows=np.unique(np.concatenate([v[0] for v in selected.values()]))
    meta=dict(feeds=n,source_rows=len(rows),positive=int(y.sum()),source_fidx_sha256=fp(ids),selected_rows=len(selected_rows),
              selected_row_ids_sha256=fp(selected_rows),matched_fallback=levels,random_detector=str(PANEL),
              detector_sha256=blend.sha256(PANEL),mean_prandom=float(prob.mean()))
    for name,(indices,sz,w,ys) in selected.items():
        np.savez(matrix_root/f'{name}-groups.npz',indices=np.searchsorted(selected_rows,indices).astype('i4'),sizes=sz,w=w,y=ys)
    np.save(matrix_root/'source-ids.npy',ids);np.save(matrix_root/'selected-rows.npy',selected_rows)
    (matrix_root/'sample.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(n,'sample',meta['source_rows'],meta['selected_rows'],flush=True)
    return selected_rows


def build_x(table,ids,selected,n):
    area=OUT/str(n); allco=table['cand_off'].to_numpy();size=table['M'].to_numpy()
    a=table[ids];co=a['cand_off'].to_numpy();ho=a['hist_off'].to_numpy();nh=a['H'].to_numpy()
    ci,cc,hi,hc,et,us=(raw(k) for k in ('cand_emb_idx','cand_category_id','hist_emb_idx','hist_category_id','hist_event_type','user_emb'))
    emb_dir=blend.TEMPLATE.parent/'train/item_embeddings'
    bank=np.memmap(emb_dir/'data.memmap',mode='r',dtype='i1',shape=tuple(json.loads((emb_dir/'data.meta').read_text())['shape']))
    expected=json.loads((fit.OUT/'train/info.json').read_text())['features']
    x=np.lib.format.open_memmap(area/'input.work.npy','w+',dtype='f2',shape=(len(selected),len(expected)))
    lo=np.searchsorted(selected,co); hirow=np.searchsorted(selected,co+size[ids])
    for bi in np.unique(ids//2048):
        ia,ib=np.searchsorted(ids,[bi*2048,(bi+1)*2048])
        # These 46 columns arise from the current slate and its history; no label aggregates or training embeddings were fitted.
        with np.load(matrix.BLOCKS/'train'/f'{bi:04d}.npz') as b:
            context=b['features']
        for k in range(ia,ib):
            sl=slice(lo[k],hirow[k])
            if sl.start==sl.stop:continue
            rawrows=selected[sl];cr=ci[rawrows];hr=slice(ho[k],ho[k]+nh[k]);h=hi[hr]
            x[sl,:len(matrix.CONTEXT)]=context[rawrows-allco[bi*2048]][:,matrix.CONTEXT]
            x[sl,len(matrix.CONTEXT):]=matrix.vector_features(bank[np.maximum(cr,0)].astype('f'),bank[np.maximum(h,0)].astype('f'),
                   us[ids[k]].astype('f'),et[hr],hc[hr],cc[rawrows],cr>=0,h>=0)
        if ib//32768!=(ia-1)//32768:print(n,'features',ib,'/',len(ids),flush=True)
    x.flush();del x;(area/'input.work.npy').replace(area/'input.npy')


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    t=pl.read_parquet(blend.FLAT/'train/feeds.parquet')
    chosen=choose(t)
    for n in SETTINGS:
        ids,p=chosen[n];area=OUT/str(n)
        if (area/'input.npy').exists():continue
        selected=pack_groups(t,ids,p,n);build_x(t,ids,selected,n)


def learn():
    info=json.loads((fit.OUT/'train/info.json').read_text())
    for n in SETTINGS:
        area=OUT/str(n); x=fit.prepare_x(np.load(area/'input.npy',mmap_mode='r'),info)
        for arm in ['hybrid','local']:
            if (area/f'{arm}.lgb').exists():continue
            groups=dict(np.load(area/f'{arm}-groups.npz'))
            ds=lgb.Dataset(x[groups['indices']],label=groups['y'],feature_name=info['features'],group=groups['sizes'],
                           weight=np.repeat(groups['w'],groups['sizes']))
            m=lgb.train(dict(PARAMS,objective=conditional),ds,num_boost_round=max(ROUNDS))
            m.save_model(str(area/f'{arm}.lgb'));print('trained',n,arm,flush=True)


def evaluate():
    t,r,k=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),t,r,k)
    y=labels['target'].to_numpy();masks=blend.wave_masks(t); e=masks['early'];er=e[r];ons=np.ones(e.sum(),bool)
    ts=t.filter(e);re=np.repeat(np.arange(e.sum()),ts['M'].to_numpy())
    ts=ts.with_columns(pl.Series('cand_off',np.r_[0,np.cumsum(ts['M'].to_numpy())[:-1]]))
    vx,vi,_=fit.matrix('val');vx=fit.prepare_x(vx,vi)
    corrected=z(np.load(fit.OUT/'corrected-val.npy'),t,r)
    fdx=z(np.load(blend.CACHE/'fdx-pilot-all/fdx-val.npy'),t,r)
    stack=z(np.load(scores.OUT/'residual-val.npy'),t,r)
    grid={};cache={}
    for n in SETTINGS:
        for arm in ['hybrid','local']:
            m=lgb.Booster(model_file=str(OUT/str(n)/f'{arm}.lgb'))
            for steps in ROUNDS:
                pred=z(m.predict(vx[er],num_iteration=steps,num_threads=3).astype('f'),ts,re)
                for w in [0,.25,.5,.75,1]:
                    sc=(1-w)*corrected[er]+w*pred
                    grid[n,arm,steps,w]=float(scores.pack(sc,y[er],ts,ons).mean())
    # Freeze on early separately at each training scale so the change in cohort size is measurable.
    choices={n:max((c for c in grid if c[0]==n),key=grid.get) for n in SETTINGS}
    independent={n:max((c for c in grid if c[0]==n and c[3]==1),key=grid.get) for n in SETTINGS}
    summaries={}
    for tag,group in [('mixed',choices),('native',independent)]:
        summaries[tag]={}
        for n,key_ in group.items():
            n,arm,steps,w=key_;m=lgb.Booster(model_file=str(OUT/str(n)/f'{arm}.lgb'))
            q=z(m.predict(vx,num_iteration=steps,num_threads=3).astype('f'),t,r)
            val=(1-w)*corrected+w*q
            np.save(OUT/str(n)/f'{tag}-val.npy',val)
            curves,_=scores.official_report(labels,val,t,r,masks)
            summaries[tag][n]=dict(choice=key_,waves=curves)
            cache[tag,n]=val
    chosen=cache['mixed',max(SETTINGS)];stand=cache['native',max(SETTINGS)]
    cv=scores.pack(corrected,y,t,masks['all']); nv=scores.pack(chosen,y,t,masks['all'])
    comparisons={name:blend.pair(nv[mask],cv[mask],t['user_id'].to_numpy()[mask],t['feed_id'].to_numpy()[mask])
                 for name,mask in masks.items()}
    secondary={}
    for name,base in [('fdx',fdx),('stack',stack)]:
        grd={w:float(scores.pack(((1-w)*base+w*stand)[er],y[er],ts,ons).mean()) for w in [0,.03125,.0625,.125,.25,.5]}
        w=max(grd,key=grd.get)
        sc=(1-w)*base+w*stand
        lines,_=scores.official_report(labels,sc,t,r,masks)
        ctrl,_=scores.official_report(labels,base,t,r,masks)
        pv=scores.pack(sc,y,t,masks['all']);bv=scores.pack(base,y,t,masks['all'])
        ci={wave:blend.pair(pv[mask],bv[mask],t['user_id'].to_numpy()[mask],t['feed_id'].to_numpy()[mask])
            for wave,mask in masks.items()}
        secondary[name]=dict(weight=w,grid=grd,waves=lines,control=ctrl,paired=ci)
        np.save(OUT/f'{name}-val.npy',sc)
    del vx
    t,r,k=blend.load_split(blend.FLAT,'test',scores.ALIGN['test'])
    tx,ti,_=fit.matrix('test');tx=fit.prepare_x(tx,ti)
    corrected=z(np.load(fit.OUT/'corrected-test.npy'),t,r)
    native=None
    for tag,group in [('mixed',choices),('native',independent)]:
        n,arm,steps,w=group[max(SETTINGS)]
        m=lgb.Booster(model_file=str(OUT/str(n)/f'{arm}.lgb'))
        q=z(m.predict(tx,num_iteration=steps,num_threads=3).astype('f'),t,r)
        pred=(1-w)*corrected+w*q
        np.save(OUT/str(n)/f'{tag}-test.npy',pred)
        if tag=='native':native=pred
    for name,path in [('fdx',blend.CACHE/'fdx-pilot-all/fdx-test.npy'),('stack',scores.OUT/'residual-test.npy')]:
        base=z(np.load(path),t,r); w=secondary[name]['weight']; sc=(1-w)*base+w*native
        np.save(OUT/f'{name}-test.npy',sc)
        secondary[name]['test']=blend.serialize_submission(OUT/f'{name}-submission.parquet',sc,k,blend.TEMPLATE)
    res=dict(panel_sha=blend.sha256(PANEL),sample={n:json.loads((OUT/str(n)/'sample.json').read_text()) for n in SETTINGS},
             early_grid={str(k):v for k,v in grid.items()},source=summaries,paired_large_vs_corrected=comparisons,strong=secondary)
    for path in [OUT/'results.json',Path(__file__).parent/'scaled.json']:path.write_text(json.dumps(res,indent=2)+'\n')
    print('native',summaries['native'],'strong',{k:v['waves'] for k,v in secondary.items()},flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['prepare','learn','evaluate']);args=a.parse_args()
    {'prepare':prepare,'learn':learn,'evaluate':evaluate}[args.stage]()
