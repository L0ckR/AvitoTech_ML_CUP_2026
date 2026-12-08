"""Estimate preference with matched exposure risk sets and separate terminal/nonterminal choices."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
import polars as pl
from ..dec04_exposure import fit
from ..dec04_stack import scores
from ..fdx_pilot import blend, verify

D=fit.OUT.parent/'dec04_terminal'
PARAMS=dict(learning_rate=.045,num_leaves=23,min_data_in_leaf=200,max_bin=127,feature_fraction=.88,
            lambda_l2=8,deterministic=True,force_col_wise=True,verbosity=-1,num_threads=3,seed=421)
ROUNDS=[50,150,300]


def source():
    table=pl.read_parquet(blend.FLAT/'train/feeds.parquet',columns=['user_id','timestamp'])
    x,info,r=fit.matrix('train')
    use=r['adapted']
    sizes=np.diff(r['starts'])[use]; row_keep=np.repeat(use,np.diff(r['starts']))
    xs=fit.prepare_x(x,info,row_keep); ys=r['labels'][row_keep]
    starts=np.cumsum(sizes)-sizes
    f=np.repeat(np.arange(len(sizes)),sizes)
    pos=r['positions'][row_keep].astype('i4')
    mx=np.maximum.reduceat(pos,starts)
    delta=mx[f]-pos
    short=mx[f]<30; terminal=(short&(delta==2))|(~short&(delta==0))|((mx[f]==30)&(delta==2))
    suffix=short & (delta<2)
    p=r['p'][use];uid=table[r['ids'][use]]['user_id'].to_numpy()
    yfeed=np.add.reduceat(ys.astype('i4'),starts)
    source_sha=hashlib.sha256(r['ids'][use].astype('<i8')).hexdigest()
    audit={'train_feeds':int(len(sizes)),'rows':int(len(ys)),'source_sha256':source_sha,'clicks':int(ys.sum()),
           'terminal_click_share':float(ys[terminal].sum()/ys.sum()),'cells':{}}
    for size,md in [('short',mx<30),('exact30',mx==30),('long',mx>30)]:
        for edge,c in [('end',delta==0),('end_minus_2',delta==2),('all_other',~np.isin(delta,[0,2]))]:
            m=c&md[f];audit['cells'][f'{size}/{edge}']={'rows':int(m.sum()),'clicks':int(ys[m].sum()),'ctr':float(ys[m].mean())}
    return xs,info,dict(y=ys,rows=f,starts=starts,sizes=sizes,p=p,user=uid,pos=pos,mx=mx,term=terminal,
                        suffix=suffix,yfeed=yfeed,delta=delta),audit


def key(*xs):
    out=np.asarray(xs[0],dtype=np.int64)
    for x in xs[1:]:
        x=np.asarray(x,dtype='i8')
        out=out*(int(x.max())+1)+x
    return out


class Pools:
    def __init__(self,code,neg):
        self.code=code;sort=np.argsort(code[neg],kind='stable')
        self.rows=neg[sort];self.code_values=code[self.rows]

    def rows_for(self,i):
        c=self.code[i];lo,hi=np.searchsorted(self.code_values,[c,c+1])
        return self.rows[lo:hi]


def matches(d):
    y=d['y'];f=d['rows'];pos=d['pos'];mx=d['mx'][f];delta=d['delta']
    poscell=np.digitize(pos,[1,2,3,4,5,7,10,14,20,28,40,58,80,112,160,225])
    sizecell=np.digitize(mx,[10,18,24,29,30,31,45,65,90,120,165,225])
    endcell=np.where(d['term'],1,np.where(delta<3,2,np.where(delta<7,3,0)))
    randomcell=np.digitize(d['p'][f],[.3,.8]);countcell=np.minimum(d['yfeed'][f],3)
    neg=np.flatnonzero((y==0)&~d['suffix'])
    pools=[Pools(key(poscell,sizecell,endcell,randomcell,countcell),neg),
           Pools(key(poscell,sizecell,endcell,randomcell),neg),Pools(key(poscell,endcell,randomcell),neg),
           Pools(key(poscell,endcell),neg),Pools(key(endcell),neg)]
    rng=np.random.default_rng(6259)
    parts={name:[] for name in ('cross','local','hybrid')}; types={name:[] for name in parts}
    fallback=np.zeros(len(pools),'i4')
    positive=np.flatnonzero(y)
    for i in positive:
        group=f[i]; user=d['user'][group]; n=d['sizes'][group]; o=d['starts'][group]
        a=np.arange(o,o+n)
        local=a[(y[a]==0)&~d['suffix'][a]]
        if len(local):
            # Nearby positions bracket the click. After the structural stop no exposure is assumed.
            dist=np.abs(pos[local]-pos[i])
            local=local[np.argsort(dist,kind='stable')[:14]]
            local=rng.choice(local,min(8,len(local)),replace=False)
        for k,pool in enumerate(pools):
            choices=pool.rows_for(i)
            if len(choices)<12:continue
            # Rejection sampling avoids repeatedly copying large strata.
            pick=choices[rng.integers(len(choices),size=30)]
            eligible=f[pick]!=group
            if user>0:eligible&=d['user'][f[pick]]!=user
            cross=np.unique(pick[eligible]);rng.shuffle(cross)
            if len(cross)>=8:break
        else: raise ValueError(f'No eligible matched controls for {i}')
        fallback[k]+=1
        for kind,index in [('local',local),('cross',cross[:8]),('hybrid',np.r_[local[:4],cross[:4]])]:
            if len(index):
                vals=np.r_[i,index]
                assert y[vals[0]] and not y[vals[1:]].any()
                parts[kind].append(vals);types[kind].append(d['term'][i])
    return parts,{k:np.asarray(v) for k,v in types.items()},fallback.tolist()


def conditional(pred, dataset):
    # All risk sets contain one click; exponentiating after group centring gives exact set-wise likelihood.
    sizes=dataset.get_group();starts=np.cumsum(sizes)-sizes
    group=np.repeat(np.arange(len(sizes)),sizes)
    e=np.exp(pred-np.maximum.reduceat(pred,starts)[group])
    p=e/np.add.reduceat(e,starts)[group];weight=dataset.get_weight()
    return (p-dataset.get_label())*weight,np.maximum(p*(1-p)*weight,1e-7)


def train(x, y, d, named, keep, names):
    groups=[g for g,k in zip(named,keep,strict=True) if k]
    indices=np.concatenate(groups)
    sizes=np.asarray([len(g) for g in groups],dtype='i4')
    # One feed's influence depends on the ideal DCG, preserving the competition's per-feed weighting.
    npos=d['yfeed'][d['rows'][np.array([g[0] for g in groups])]]
    dcg=np.cumsum(1/np.log2(2+np.arange(int(npos.max()))))
    weights=(1/dcg[npos-1]).astype('f')
    ds=lgb.Dataset(x[indices],feature_name=names,label=y[indices],group=sizes,weight=np.repeat(weights,sizes))
    return lgb.train(dict(PARAMS,objective=conditional),ds,num_boost_round=max(ROUNDS))


def z(v,t,r):
    sizes=t['M'].to_numpy(); starts=t['cand_off'].to_numpy()
    centered=v-(np.add.reduceat(v.astype('d'),starts)/sizes)[r]
    return (centered/np.maximum(np.sqrt(np.add.reduceat(centered**2,starts)/sizes)[r],1e-7)).astype('f')


def predictions(x,models,rounds,t,r):
    out={}
    for name,m in models.items():
        out[name]=z(m.predict(x,num_iteration=rounds,num_threads=3).astype('f'),t,r)
    for w in [.2,.5,.8]:
        out[f'experts_{w}']=(w*out['terminal']+(1-w)*out['nonterminal']).astype('f')
    return out


def main():
    D.mkdir(parents=True,exist_ok=True)
    x,info,d,audit=source(); parts,types,fallback=matches(d)
    audit['matched_stratum_fallback']=fallback
    (D/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('source',audit,flush=True)
    models={}
    for arm,kind,which in [('local','local','both'),('cross','cross','both'),('hybrid','hybrid','both'),
                           ('terminal','cross','terminal'),('nonterminal','cross','nonterminal')]:
        selected=types[kind] if which=='terminal' else ~types[kind] if which=='nonterminal' else np.ones(len(types[kind]),'?')
        models[arm]=train(x,d['y'],d,parts[kind],selected,info['features'])
        models[arm].save_model(str(D/f'{arm}.lgb'));print('trained',arm,selected.sum(),flush=True)
    del x,parts,d
    t,r,k=blend.load_split(blend.FLAT,'val',scores.ALIGN['val']);labels=verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),t,r,k)
    y=labels['target'].to_numpy(); masks=blend.wave_masks(t); e=masks['early']; er=e[r]
    vx,vi,_=fit.matrix('val'); vx=fit.prepare_x(vx,vi)
    corrected=z(np.load(fit.OUT/'corrected-val.npy'),t,r)
    # Choose across all training-only arms and blends strictly on early.
    grid={}
    for n in ROUNDS:
        tmp=predictions(vx[er],models,n,t.filter(e).with_columns(pl.Series('cand_off',
                    np.r_[0,np.cumsum(t['M'].to_numpy()[e])[:-1]])),np.repeat(np.arange(e.sum()),t['M'].to_numpy()[e]))
        for arm,p in tmp.items():
            for w in [0,.25,.5,.75,1]:
                v=(1-w)*corrected[er]+w*p
                grid[n,arm,w]=float(scores.pack(v,y[er],t.filter(e),np.ones(e.sum(),bool)).mean())
    win=max(grid,key=grid.get);n,arm,w=win
    temp=predictions(vx,models,n,t,r)
    val=(1-w)*corrected+w*temp[arm]
    np.save(D/'terminal-val.npy',val)
    np.save(D/'standalone-val.npy',temp[arm])
    official,sig=scores.official_report(labels,val,t,r,masks)
    raw,_=scores.official_report(labels,corrected,t,r,masks)
    cf=scores.pack(corrected,y,t,masks['all']);vf=scores.pack(val,y,t,masks['all'])
    pairs={name:blend.pair(vf[mask],cf[mask],t['user_id'].to_numpy()[mask],t['feed_id'].to_numpy()[mask])
           for name,mask in masks.items()}
    comparator={name:{wave:float(scores.pack(p,y,t,mask).mean()) for wave,mask in masks.items()} for name,p in temp.items()}
    del vx,temp
    tx,ti,_=fit.matrix('test'); tx=fit.prepare_x(tx,ti)
    t,r,k=blend.load_split(blend.FLAT,'test',scores.ALIGN['test'])
    temp=predictions(tx,models,n,t,r)
    corrected=z(np.load(fit.OUT/'corrected-test.npy'),t,r)
    test=(1-w)*corrected+w*temp[arm];np.save(D/'terminal-test.npy',test)
    np.save(D/'standalone-test.npy',temp[arm])
    rec=blend.serialize_submission(D/'submission.parquet',test,k,blend.TEMPLATE)
    report=dict(source=audit,selected=win,grid={str(k):v for k,v in grid.items()},waves=official,corrected=raw,
                paired=pairs,standalones_at_selected_round=comparator,official_sha=sig,test=rec)
    (D/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    (Path(__file__).parent/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('selected',win,official,flush=True)

if __name__=='__main__':main()
