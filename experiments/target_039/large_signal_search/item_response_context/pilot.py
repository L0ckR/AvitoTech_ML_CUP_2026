"""Evaluate a response-specific numeric direction for exact items on crossed and complete slates."""
import json
import numpy as np
from .bank import CROSS,HERE,WORK,TAGS,save
from ..slate_kernel_projection.evaluate import fit,center,GRID
from ..slate_state_distribution.run import ARCH,PACK
from ..target_guided_updates.evaluate import assess,compare,official_scorer
from ..sequential_transducer.context_readout.fit import make_baseline


def features(item,cat,value,bank):
    ids=bank['ids'];ix=np.searchsorted(ids,item);q=ix.clip(0,len(ids)-1)
    yes=(ix<len(ids))&(ids[q]==item)
    n=np.where(yes,bank['n'][q],0)
    scale=bank['scale'];c=np.asarray(cat,'i4').clip(0,127);value=value.astype('f4')
    shrink=(n/(n+4.)).astype('f4')
    rel=((value-bank['mid'][q])/scale).clip(-5,5)*yes[:,None]
    centered_mid=(bank['mid'][q]-bank['mid_cat'][c])/scale
    common=np.column_stack([yes,shrink,value*yes[:,None],rel,rel**2,shrink[:,None]*rel,
                            np.abs(rel),centered_mid*yes[:,None]]).astype('f4')
    arms={};dots={}
    for arm in ['true','sham']:
        delta=(bank[arm][q]-bank[arm+'_cat'][c])/scale
        delta*=shrink[:,None]
        arms[arm]=(rel[:,:,None]*delta[:,None,:]).reshape(len(n),25).astype('f4')
        dots[arm]=np.einsum('ij,ij->i',rel,delta)
    dots['category_direction']=np.einsum('ij,ij->i',rel,bank['true_cat'][c]/scale)*shrink
    return common,arms,dots,n


def crossed(bank):
    results={}
    for tag in TAGS:
        root=CROSS/tag
        def get(k):return np.load(root/(k+'.npy'),mmap_mode='r')
        item,cat,raw,roster=(get(k) for k in ('item','cat','x','roster'))
        uid=get('uid');t=get('time')
        assert np.all(item.reshape(-1,4)==roster[:,[0,1,1,0]]) and t.min()>=1789689600
        assert not np.intersect1d(uid,np.load(WORK/'docs.npz')['uid']).size
        _,_,v,n=features(item,cat,raw,bank);n=n.reshape(-1,4)
        ok_any=n.max(1)>0; results[tag]={}
        signs={k:np.sum(z.reshape(-1,4)*np.array([1,-1,1,-1]),axis=1) for k,z in v.items()}
        for case,valid in [('all',np.ones(len(n),bool)),('at_least_one_id',ok_any),('both_ids',n.min(1)>0),('both_ids_at_least_two_pairs',n.min(1)>=2)]:
            def count(x):return int(np.count_nonzero(valid&x))
            def result(z):
                s0=z[valid];return {'correct':count(z>1e-7),'incorrect':count(z< -1e-7),'ties':count(abs(z)<=1e-7),
                         'accuracy':float((.5*(abs(s0)<=1e-7)+(s0>1e-7)).mean()) if len(s0) else None}
            a,b=signs['true'],signs['sham']
            results[tag][case]={'assignments':int(valid.sum()),'unique_buyers':len(np.unique(roster[valid,4:6])),
                'scores':{k:result(z) for k,z in signs.items()},'fixed_sham':count((a>1e-7)&(b< -1e-7)),
                'spoiled_sham':count((a< -1e-7)&(b>1e-7))}
    save('crossed',results)


def official(bank):
    with np.load(ARCH) as z:d={k:z[k] for k in ('f','i','y','b','off','fit','cal','early','late')}
    canonical,b,fitmask,_=make_baseline();n=np.diff(d['off'])
    np.testing.assert_array_equal(fitmask,np.repeat(d['fit'],n));np.testing.assert_array_equal(b,d['b'])
    for k in 'fiy':np.testing.assert_array_equal(canonical[k],d[k])
    with np.load(PACK/'val.npz') as q:
        item=q['item'];f=np.repeat(q['feed'],np.diff(q['offset']));order=np.lexsort((item,f))
        for k,v in [('f',f),('i',item),('y',q['target'])]:np.testing.assert_array_equal(d[k],v[order])
        cat=q['cat'][order];x=q['raw'][order]
    common,arms,raw,support=features(d['i'],cat,x,bank);active=support>0
    scores={};w={}
    # Training centers the design by slate without changing the softmax likelihood;
    # restore raw dot products for an exactly zero update at unsupported items.
    def train(name,values):
        _,params=fit(values,d);w[name]=params
        out=np.empty(len(values),'f8')
        weights=np.asarray(params['coef'])
        for a in range(0,len(values),100000):out[a:a+100000]=values[a:a+100000].astype('f8')@weights
        return out
    scores['common']=train('common',common)
    for k in ['true','sham']:
        scores['full_'+k]=train('full_'+k,np.column_stack([common,arms[k]]))
        scores[k]=scores['full_'+k]-scores['common'];scores['dot_'+k]=raw[k]
    scores['category_direction']=raw['category_direction']
    for z in scores.values():assert np.isfinite(z).all() and not np.any(z[~active])
    st=d['off'][:-1]
    def rms(z):
        cz=center(z.astype('f8'),d['off'])
        return np.sqrt(np.mean((np.add.reduceat(cz*cz,st)/n)[d['fit']]))
    scales={k:float(rms(b)/rms(v)) if rms(v)>1e-12 else 0 for k,v in scores.items()}
    for k in ('sham','full_sham','dot_sham'):scales[k]=scales[k.replace('sham','true')]
    save('weights',dict(coefs=w,scales=scales))
    masks={k:np.repeat(d[k],n) for k in ('cal','early','late')}
    def pick(z,k):m=masks[k];return assess(z[m],d['f'][m],d['i'][m],d['y'][m])
    def pred(k,a):return b if a==0 else (b.astype('f8')+a*scales[k]*scores[k]).astype('f4')
    refs={k:pick(b,k) for k in masks}
    curve={k:[float((pick(pred(k,a),'cal')['ndcg']-refs['cal']['ndcg']).mean()) for a in GRID] for k in scores}
    alpha={k:GRID[int(np.argmax(v))] for k,v in curve.items()}
    out=dict(grid=GRID,weights=alpha,curves=curve,waves={})
    for k in ('early','late'):
        m=masks[k];r=refs[k];yy=d['y'][m]
        oracle=b.copy();oracle[active&(d['y']>0)]=b.max()+2;oracle[active&(d['y']==0)]=b.min()-2
        partial={'feeds':len(r['ndcg']),'candidate_rows':int(m.sum()),'supported_candidates':int((m&active).sum()),'supported_positives':int(d['y'][m&active].sum()),
                 'supported_feeds':len(np.unique(d['f'][m&active])), 'base':float(r['ndcg'].mean()),
                 'oracle_move_supported':float((pick(oracle,k)['ndcg']-r['ndcg']).mean()),'arms':{}}
        for key in scores:
            obs={}
            for mode,al in [('selected',alpha[key]),('same_dose',alpha[key.replace('sham','true')]),('fixed_eighth',.125)]:
                z=pred(key,al)
                v=assess(z[m],d['f'][m],d['i'][m],yy,official_scorer() if key=='true' and mode=='selected' else None)
                obs[mode]=compare(v,r,yy)
            partial['arms'][key]=obs
        out['waves'][k]=partial
    out['test_qualified']=all(r['arms']['true']['selected']['delta']>max(0,r['arms']['sham']['selected']['delta'],r['arms']['sham']['same_dose']['delta']) for r in out['waves'].values())
    save('official',out)
    print(alpha,[(k,r['arms']['true']['selected']['delta'],r['arms']['sham']['selected']['delta']) for k,r in out['waves'].items()],flush=True)


if __name__=='__main__':
    with np.load(WORK/'bank.npz') as z:bank={k:z[k] for k in z.files}
    crossed(bank);official(bank)
