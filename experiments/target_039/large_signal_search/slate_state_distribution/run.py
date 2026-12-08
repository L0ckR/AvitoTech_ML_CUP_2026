"""Distil the conditional probability on actual displayed candidates and its first-order expansion."""
import ctypes
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from ..forecast_state_full.run import clocks, common_motion, common_predict, matched_targets, tangent, unit
from ..market.graph import RAW_TRAIN, RAW_VAL, embeddings
from ..target_guided_updates.evaluate import assess, compare, official_scorer

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-slate-state-distribution')
PACK=Path('/tmp/avito-forecast-state-full')
ARCH=Path('/tmp/avito-metric-policy/data.npz')
GRID=[0,1/32,1/16,1/8,1/4,1/2]
NAMES=['linear','probability','foreign_linear','foreign_probability']
D=57


def save(path, obj):
    part=path.with_suffix('.partial')
    part.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    os.replace(part,path)


def protected():
    folder=Path('/tmp/avito-sequential-transducer')
    ids=np.unique(np.concatenate([np.load(x) for mode in ['val','test'] for x in (folder/mode).glob('*/uid.npy')]))
    return ids[ids>0]


def build():
    WORK.mkdir(exist_ok=True)
    lib=WORK/'fields.so'
    subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp','-shared','-fPIC',str(HERE/'features.cpp'),'-o',str(lib)],check=True)
    dll=ctypes.CDLL(str(lib))
    assert dll.dimension()==D
    p=ctypes.c_void_p
    dll.design.argtypes=[ctypes.c_int,ctypes.c_int]+[p]*13
    dll.design.restype=None
    return dll


def getdata(split):
    fields='feed uid ts offset item hist_idx hcat hist_n cand_idx cat raw user target'.split()
    if split=='train':
        fields+='next_user next_ts state_valid held pair_pos pair_hard'.split()
    with np.load(PACK/f'{split}.npz') as a:
        return {k:np.ascontiguousarray(a[k]) for k in fields}


def labels(d):
    u=unit(d['user'].astype('f4'));v=unit(d['next_user'].astype('f4'))
    t=tangent(v,u);norm=np.linalg.norm(t,axis=1)
    truth=t/np.maximum(norm[:,None],.12)
    truth[norm<1e-5]=0
    ok=d['state_valid']&~np.isin(d['uid'],protected())
    tr=np.flatnonzero(ok&~d['held'])
    ho=np.flatnonzero(ok&d['held'])
    assert max(d['next_ts'][tr])<min(d['ts'][ho])
    assert not np.intersect1d(d['uid'][tr],d['uid'][ho]).size
    clock=clocks(d['ts'])
    coef=common_motion(u,clock,truth,tr)
    common=common_predict(u,clock,coef)
    tr,fake,match=matched_targets(d,u,truth,common,tr)
    train=np.zeros(len(u),bool);train[tr]=True
    hold=np.zeros(len(u),bool);hold[ho]=True
    return np.ascontiguousarray(truth),np.ascontiguousarray(fake),train,hold,match


def run_blocks(split,d,dll,truth=None,sham=None,train=None):
    table=embeddings(RAW_TRAIN if split=='train' else RAW_VAL)
    off=d['offset']; n=len(off)-1
    arr=np.lib.format.open_memmap(WORK/f'{split}-features.npy',mode='w+',dtype='f2',shape=(int(off[-1]),D))
    teachers=None
    if truth is not None:
        teachers=np.lib.format.open_memmap(WORK/'teachers.npy',mode='w+',dtype='f4',shape=(int(off[-1]),2))
    gram=np.zeros((D,D),'f8');xy=np.zeros((D,4),'f8')
    for lo in range(0,n,600):
        hi=min(lo+600,n);sl=slice(off[lo],off[hi]);sizes=np.diff(off[lo:hi+1]);st=off[lo:hi]-off[lo]
        x=np.empty((sum(sizes),D),'f4')
        g=np.empty((len(x),2),'f4') if truth is not None else None
        args=[off,d['cand_idx'],d['cat'],d['raw'],d['hist_idx'],d['hcat'],d['hist_n'],d['user'],table,truth,sham,x,g]
        dll.design(lo,hi,*[None if a is None else a.ctypes.data for a in args])
        x-=np.repeat(np.add.reduceat(x,st,axis=0)/sizes[:,None],sizes,axis=0).astype('f4')
        arr[sl]=x
        if g is None: continue
        z=np.exp(g.astype('f8'))
        z=z/np.repeat(np.add.reduceat(z,st,axis=0)/sizes[:,None],sizes,axis=0)-1
        g-=np.repeat(np.add.reduceat(g,st,axis=0)/sizes[:,None],sizes,axis=0).astype('f4')
        teachers[sl]=np.column_stack([g[:,0],z[:,0]])
        y=np.column_stack([g[:,0],z[:,0],g[:,1],z[:,1]])
        wt=np.repeat(train[lo:hi].astype('f8')/sizes,sizes)
        xx=np.asarray(arr[sl],dtype='f8')
        gram+=xx.T@(xx*wt[:,None]);xy+=xx.T@(wt[:,None]*y)
        if lo%30000==0: print(split,lo,'of',n,flush=True)
    if truth is None: return
    norm=np.diag(gram).clip(1e-12)
    coef=np.linalg.solve(gram+.02*np.diag(norm)+1e-6*np.eye(D),xy)
    np.save(WORK/'coef.npy',coef)
    return coef


def apply(split,coef):
    x=np.load(WORK/f'{split}-features.npy',mmap_mode='r')
    out=np.empty((len(x),4),'f4')
    for a in range(0,len(x),100000):
        z=slice(a,min(a+100000,len(x)))
        out[z]=np.asarray(x[z],dtype='f4')@coef.astype('f4')
    return out


def prep():
    dll=build()
    d=getdata('train');truth,fake,fit,held,match=labels(d)
    coef=(np.load(WORK/'coef.npy') if '--resume' in sys.argv else run_blocks('train',d,dll,truth,fake,fit))
    scores=apply('train',coef)
    off=d['offset']
    aux=dict(match=match,fit_buyers=int(fit.sum()),fit_items=int(np.diff(off)[fit].sum()),held_buyers=int(held.sum()),
             excluded_because_known_val_or_test=int(np.sum(d['state_valid']&np.isin(d['uid'],protected()))),
             fit_full_histories=int(np.sum(fit&(d['hist_n']==256))),source_history_events=int(d['hist_n'][fit].sum()),
             latest_fit_endpoint=int(d['next_ts'][fit].max()),first_held_anchor=int(d['ts'][held].min()))
    t=np.load(WORK/'teachers.npy',mmap_mode='r')
    mask=np.repeat(held,np.diff(off));w=np.repeat(1/np.diff(off)[held],np.diff(off)[held]);tt=np.asarray(t[mask],'f8')
    names=NAMES+['curvature','foreign_curvature','teacher']
    hscore=np.column_stack([scores[mask],scores[mask,1]-scores[mask,0],scores[mask,3]-scores[mask,2],tt[:,1]])
    aux['teacher_agreement']={}
    for j,k in enumerate(names):
        v=hscore[:,j].astype('f8')
        target=tt[:,1]-tt[:,0] if 'curvature' in k else tt[:,1]
        aux['teacher_agreement'][k]=float((w*(v*target)).sum()/np.sqrt((w*v*v).sum()*(w*target*target).sum()))
    pair=np.flatnonzero(held&(d['pair_pos']>=0)&(d['pair_hard']>=0))
    r=d['pair_pos'][pair];q=d['pair_hard'][pair]
    assert np.all((off[pair]<=r)&(r<off[pair+1])) and np.all(d['target'][r]==1) and np.all(d['target'][q]==0)
    margin=np.column_stack([scores[r]-scores[q],(scores[r,1]-scores[q,1])-(scores[r,0]-scores[q,0]),
             (scores[r,3]-scores[q,3])-(scores[r,2]-scores[q,2]),t[r,1]-t[q,1]])
    aux['hard_pairs']=len(r);aux['hard_accuracy']={k:float(((margin[:,j]>0)+.5*(margin[:,j]==0)).mean()) for j,k in enumerate(names)}
    aux['held_full_ndcg']={}
    feed=np.repeat(d['feed'][held],np.diff(off)[held])
    for j,k in enumerate(names):
        a=assess(hscore[:,j],feed,d['item'][mask],d['target'][mask])
        aux['held_full_ndcg'][k]=float(a['ndcg'].mean())
    save(HERE/'source.json',aux)
    del d, scores, hscore,tt,t
    d=getdata('val');run_blocks('val',d,dll);scores=apply('val',coef)
    with np.load(ARCH) as a:
        fi=np.repeat(d['feed'],np.diff(d['offset']));order=np.lexsort((d['item'],fi))
        for k,val in [('f',fi),('i',d['item']),('y',d['target'])]:
            np.testing.assert_array_equal(a[k],val[order])
    valid=(d['user']!=0).any(1)
    scores[~np.repeat(valid,np.diff(d['offset']))]=0
    assert np.isfinite(scores).all()
    np.save(WORK/'canonical-val.npy',scores[order])


def evaluate():
    with np.load(ARCH) as a:d={k:a[k] for k in ['f','i','y','off','fit','cal','early','late','b']}
    from ..sequential_transducer.context_readout.fit import make_baseline
    orig,base,fit,_=make_baseline()
    for k in 'fiy':np.testing.assert_array_equal(d[k],orig[k])
    np.testing.assert_array_equal(base,d['b'])
    n=np.diff(d['off']);np.testing.assert_array_equal(fit,np.repeat(d['fit'],n));st=d['off'][:-1]
    masks={k:np.repeat(d[k],n) for k in ['fit','cal','early','late']}
    val=np.load(WORK/'canonical-val.npy')
    s={k:val[:,j].astype('f8') for j,k in enumerate(NAMES)}
    s.update(curvature=s['probability']-s['linear'],foreign_curvature=s['foreign_probability']-s['foreign_linear'])
    families={'curvature':['curvature','foreign_curvature'],'probability':['probability','foreign_probability','linear','foreign_linear']}
    w=np.repeat(d['fit']/n,n)
    def rms(x):
        z=x-np.repeat(np.add.reduceat(x,st)/n,n)
        return np.sqrt(w@(z*z)/d['fit'].sum())
    scales={k:float(rms(base.astype('f8'))/rms(s[primary])) for primary,group in families.items() for k in group}
    def get(k,v,wave):
        m=masks[wave];pred=base[m] if v==0 else (base[m]+v*scales[k]*s[k][m]).astype('f4')
        return assess(pred,d['f'][m],d['i'][m],d['y'][m],official_scorer() if v==0 else None)
    a0={wave:get('probability',0,wave) for wave in ['cal','early','late']}
    curve={k:[float((get(k,v,'cal')['ndcg']-a0['cal']['ndcg']).mean()) for v in GRID] for k in s}
    selected={k:GRID[int(np.argmax(v))] for k,v in curve.items()}
    out={'grid':GRID,'scale':scales,'curve':curve,'weights':selected,'waves':{}}
    for wave in ['early','late']:
        y=d['y'][masks[wave]]
        row={'base_ndcg':float(a0[wave]['ndcg'].mean()),'feeds':len(a0[wave]['ndcg']),'families':{}}
        for primary,group in families.items():
            rr={}
            for tag in ('selected','same_dose','fixed_eighth'):
                q={k:get(k,selected[k] if tag=='selected' else selected[primary] if tag=='same_dose' else 1/8,wave) for k in group}
                rr[tag]={'vs_base':{k:compare(sv,a0[wave],y) for k,sv in q.items()},
                         'real_vs_control':{k:compare(q[primary],sv,y) for k,sv in q.items() if k!=primary}}
            row['families'][primary]=rr
        out['waves'][wave]=row
    save(HERE/'official.json',out)


if __name__=='__main__':
    if len(sys.argv)<2 or sys.argv[1] in ('prep','--resume'):prep()
    if len(sys.argv)<2 or sys.argv[1] in ('evaluate','--resume'):evaluate()
