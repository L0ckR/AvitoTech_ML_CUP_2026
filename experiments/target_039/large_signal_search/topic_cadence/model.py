"""Transfer two sequence statistics from ordinary displays using only unordered, pre-show inputs."""
import json
import numpy as np
import lightgbm as lgb
from .data import HERE, WORK, MENU
from ..common_menu_choice.data import CUTOFF

def acc(m):
    return float(np.mean((m>0)+.5*(m==0)))

def choose_pairs(d,eligible,half):
    # Each comparison is within the same display/category; choose nearest eligible control by expected exposure.
    counts=d['hcount'] if half else d['count']
    y=d['positive'] if half else d['all_positive']
    p=d['prob'] if half else d['all_prob']
    row=d['row']; node=d['topic']
    selected=eligible&(counts>=1)
    if half:selected &= (d['count']-counts>=2)
    else:selected &= counts>=2
    ids=np.flatnonzero(selected);keys=row[ids]*54+node[ids]//64
    heads=np.r_[0,np.flatnonzero(np.diff(keys))+1,len(ids)]
    pairs=[]
    for h,j in zip(heads[:-1],heads[1:]):
        if j-h<2:continue
        tab=ids[h:j];positive=tab[y[tab]>0];negative=tab[y[tab]==0]
        if not len(positive) or not len(negative):continue
        for i in positive:
            delta=np.abs(np.log((p[i]+1e-5)/(p[negative]+1e-5)))
            rel=np.abs(np.log((counts[i])/(counts[negative])))
            ok=(rel<=.36)&(delta<=.35)
            if half:ok &= np.abs(np.log((d['count'][i]-counts[i])/(d['count'][negative]-counts[negative])))<=.36
            if ok.any():
                cand=negative[ok]
                ix=np.lexsort((node[cand],delta[ok]+rel[ok]))[0]
                pairs.append([row[i],i,cand[ix],delta[ok][ix]+rel[ok][ix]])
    if not pairs:return np.empty((0,2),int)
    arr=np.asarray(pairs);s=np.lexsort((arr[:,1],arr[:,3],arr[:,0]));idx=s[np.r_[True,np.diff(arr[s,0])!=0]]
    return arr[idx,1:3].astype(int)

def main():
    d=dict(np.load(WORK/'train.npz'));v=dict(np.load(WORK/'val.npz'));ts=np.load(MENU/'train.npz')['ts']
    held=ts[d['row']]>=CUTOFF;fit=~held
    scaled=np.exp(-np.minimum(d['x'][:,11],40)/5)
    rng=np.random.default_rng(76123)
    ids=np.flatnonzero(fit & (d['count']>=2))
    ids=rng.choice(ids,size=min(len(ids),800000),replace=False)
    preds={'recency':scaled};out={'recency':np.exp(-np.minimum(v['x'][:,11],40)/5)}
    # Same estimator, rows and features for true and permuted sequence teachers.
    labels={'clumps_real':d['real'][:,0],'clumps_sham':d['sham'][:,0],
            'alternation_real':d['real'][:,1],'alternation_sham':d['sham'][:,1],'mean_position':d['early']}
    training=lgb.Dataset(d['x'][ids],label=labels['clumps_real'][ids],categorical_feature=[0,1,2],free_raw_data=False)
    source={}
    for name,target in labels.items():
        training.set_label(target[ids]);model=lgb.train(dict(objective='regression',learning_rate=.075,num_leaves=31,min_data_in_leaf=95,
            num_threads=3,seed=18783,force_col_wise=True,verbosity=-1),training,num_boost_round=100)
        ix=np.flatnonzero(held);pred=np.zeros(len(held),'f4');pred[ix]=model.predict(d['x'][ix],num_threads=3)
        preds[name]=pred;out[name]=model.predict(v['x'],num_threads=3).astype('f4')
        scored=held&(d['count']>=2)
        source[name]={'held_r2':float(1-np.square(pred[scored]-target[scored]).sum(dtype=float)/np.square(target[scored]-target[ids].mean()).sum(dtype=float)),
                      'held_mean':float(target[scored].mean()),'held_standard_deviation':float(target[scored].std())}
    report={'training_topics':len(ids),'training_feeds':int(np.unique(d['row'][ids]).size),'held_feeds':int(np.unique(d['row'][held]).size),'reconstruction':source}
    for half,label in [(True,'disjoint_items'),(False,'all_items')]:
        pairs=choose_pairs(d,held,half);a,b=pairs.T
        comparator=dict(preds);c='cross' if half else 'real';s='cross_sham' if half else 'sham'
        for j,k in enumerate(['clumping','alternation']):
            comparator['observed_'+k]=d[c][:,j];comparator['observed_permuted_'+k]=d[s][:,j]
        comparator['expected_exposure']=d['prob' if half else 'all_prob']
        report[label]={'distinct_feeds':len(pairs),'choice_accuracy':{k:acc(z[a]-z[b]) for k,z in comparator.items()}}
    val=np.load(MENU/'val.npz');key=v['row']*3457+v['topic']+1;rowkey=val['row']*3457+val['topic']+1
    valid=val['topic']>=0;idx=np.searchsorted(key,rowkey[valid]);assert np.array_equal(key[idx],rowkey[valid])
    scores={}
    for k,x in out.items():
        z=np.zeros(len(rowkey),'f4');z[valid]=x[idx];scores[k]=z
    np.savez(WORK/'predictions.npz',**scores)
    (HERE/'source.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)

if __name__=='__main__':main()
