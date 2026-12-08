"""Distill known-vector effects, and transfer the frozen coefficients to actual omissions."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import lsq_linear

from .run import HERE, PRED
from ....production_budget_audit.evaluation.score import assess, compare, components, digest, inputs, map_to_archive, official_scorer
from ....sequential_transducer.context_readout.fit import make_baseline

GRID=(0.,.5,1.,3.)
RIDGE=.01


def load(tag, keys):
    directory=PRED/tag
    path=directory/'keys.parquet'
    assert pl.read_parquet(path).cast(keys.schema).equals(keys)
    names=['native','real','sham','center']
    if tag=='masked':names.append('zero')
    result={}
    for name in names:
        v=np.load(directory/(name+'.npy'),mmap_mode='r')
        assert v.shape==(len(keys),) and v.dtype==np.float32 and np.isfinite(v).all()
        result[name]=v.astype('f8')
    return result


def construct(values,missing):
    reference=values['native'] if missing else values['zero']
    common=values['center']-reference
    real=values['real']-values['center']
    sham=values['sham']-values['center']
    return common,real,sham


def weighted_center(matrix,original,feed):
    starts,size=components(feed)
    exp=np.exp(original-np.repeat(np.maximum.reduceat(original,starts),size))
    p=exp/np.repeat(np.add.reduceat(exp,starts),size)
    mu=np.add.reduceat(matrix*p[:,None],starts,axis=0)
    centered=matrix-np.repeat(mu,size,axis=0)
    np.testing.assert_allclose(np.add.reduceat(centered*p[:,None],starts,axis=0),0.,rtol=0,atol=4e-15)
    return centered,p/len(starts)


def fit_weight(features,target,weights):
    gram=features.T@(weights[:,None]*features)
    rhs=features.T@(weights*target)
    h=gram+RIDGE*np.diag(np.diag(gram))
    L=np.linalg.cholesky(h)
    v=lsq_linear(L.T,np.linalg.solve(L,rhs),bounds=(0.,3.),tol=1e-13)
    assert v.success
    gradient=h@v.x-rhs
    for w,g in zip(v.x,gradient):
        if w<=1e-7:assert g>=-1e-10
        elif w>=3-1e-7:assert g<=1e-10
        else:assert abs(g)<1e-10
    return v.x,dict(gram=gram.tolist(),rhs=rhs.tolist(),ridge=RIDGE,gradient=gradient.tolist())


def metric(teacher,predict,w):
    tt=np.dot(w,teacher*teacher);pp=np.dot(w,predict*predict)
    dot=np.dot(w,teacher*predict);err=np.dot(w,(teacher-predict)**2)
    return dict(r2=float(1-err/tt),cosine=float(dot/np.sqrt(tt*pp)) if pp>0 and tt>0 else None,
                teacher_rms=float(np.sqrt(tt)),predict_rms=float(np.sqrt(pp)),error_rms=float(np.sqrt(err)))


def mix(b,delta,weight):
    return b if weight==0 else (b.astype('f8')+weight*delta).astype('f4')


def main():
    f,i,y,b,archive,masks=inputs()
    _,_,fit,_=make_baseline()
    masks={'fit':fit,**masks}
    target_sizes={'fit':5006,'cal':2524,'early':2069,'late':4811}
    assert np.max(np.stack(list(masks.values())).sum(0))==1
    for k,m in masks.items(): assert len(np.unique(f[m]))==target_sizes[k]
    keys=pl.DataFrame(dict(feed_id=f,item_id=i))
    masked=load('masked',keys);val=load('val',keys)
    np.testing.assert_array_equal(masked['native'],val['native'])
    c,x,sh=construct(masked,False)
    teacher=masked['native']-masked['zero']
    matrix=np.column_stack((c,x,sh,teacher))
    centers={}
    for k,m in masks.items(): centers[k]=weighted_center(matrix[m],masked['native'][m],f[m])
    train,prob=centers['fit']
    coef,receipt=fit_weight(train[:,:2],train[:,3],prob)
    w0,w1=coef
    receipt.update(w0_common=float(w0),w1_specific=float(w1),train_feeds=5006,labels_used_in_fit=False)
    geometry={}
    for k,(z,prob) in centers.items():
        c0,real,sham,t=z.T
        predictions={'center':w0*c0,'specific':w1*real,'sham_specific':w1*sham,
            'full':w0*c0+w1*real,'sham_full':w0*c0+w1*sham,'raw_reconstruction':c0+real,
            'raw_matched_sham':c0+sham}
        geometry[k]={name:metric(t,v,prob) for name,v in predictions.items()}
        geometry[k]['additional_real_given_center']=metric(t-w0*c0,w1*real,prob)
        geometry[k]['additional_sham_given_center']=metric(t-w0*c0,w1*sham,prob)
    def archive_delta(logit_change):
        altered=(archive.astype('f8')+logit_change).astype('f4')
        return (map_to_archive(altered,archive,f,i).astype('f8')-archive)/3.
    z0=np.zeros_like(teacher);np.testing.assert_array_equal(archive_delta(z0),z0)
    c0,rx,sx=construct(val,True)
    changes={'specific':w1*rx,'specific_sham':w1*sx,'full':w0*c0+w1*rx,
        'full_sham':w0*c0+w1*sx,'center':w0*c0}
    delta={k:archive_delta(v) for k,v in changes.items()}
    m=masks['cal']
    def ranking(values,mask,judge=None):return assess(values,f[mask],i[mask],y[mask],judge)
    weights={}
    for key in ('specific','full'):
        grid=[float(ranking(mix(b[m],delta[key][m],a),m)['ndcg'].mean()) for a in GRID]
        weights[key]=dict(alpha=GRID[int(np.argmax(grid))],grid=grid)
    # Current Public already includes the archived seed with the observed vectors.
    # First remove the true vectors to define the missing comparison. Restoration
    # is measured relative to this damaged ensemble in both the seed and 1/3 ensemble.
    degraded=masked['zero']-masked['native']
    mask_changes={'removed':degraded,'native_restored':degraded+teacher,'real_full':degraded+w0*c+w1*x,
        'sham_full':degraded+w0*c+w1*sh,'center':degraded+w0*c,
        'real_specific':degraded+w1*x,'sham_specific':degraded+w1*sh}
    pseudo={k:archive_delta(v) for k,v in mask_changes.items()}
    np.testing.assert_array_equal(pseudo['native_restored'],z0)
    judge=official_scorer();out={}
    for phase,m in masks.items():
        base=b[m];yy=y[m];ref=ranking(base,m,judge)
        seed=ranking(archive[m],m,judge)
        removed_seed=ranking((archive[m].astype('f8')+degraded[m]).astype('f4'),m,judge)
        missing=ranking(mix(base,pseudo['removed'][m],1),m,judge)
        wave={'feeds':target_sizes[phase],'rows':int(m.sum()),'public':float(ref['ndcg'].mean()),
              'oracle':{'removing_vectors_from_incumbent':compare(missing,ref,yy),'true_vectors_vs_removed_public_third':compare(ref,missing,yy),
                        'true_vectors_vs_removed_seed':compare(seed,removed_seed,yy)},'pseudo_restore':{},'actual':{}}
        for arm,v in pseudo.items():
            rec=ranking(mix(base,v[m],1),m,judge)
            wave['pseudo_restore'][arm]=dict(ndcg=float(rec['ndcg'].mean()),to_removed=compare(rec,missing,yy),to_true=compare(rec,ref,yy))
        for arm in ('specific','full'):
            things={}
            for dose,alpha in [('unit',1.),('calibrated',weights[arm]['alpha']),('primary_dose',weights['specific']['alpha'])]:
                er=ranking(mix(base,delta[arm][m],alpha),m,judge)
                sh=ranking(mix(base,delta[arm+'_sham'][m],alpha),m,judge)
                ce=ranking(mix(base,delta['center'][m],alpha),m,judge)
                things[dose]={'weight':alpha,'real_ndcg':float(er['ndcg'].mean()),'real_to_public':compare(er,ref,yy),
                    'sham_to_public':compare(sh,ref,yy),'real_to_equal_sham':compare(er,sh,yy),
                    'real_to_equal_center':compare(er,ce,yy),'center_to_public':compare(ce,ref,yy)}
            wave['actual'][arm]=things
        out[phase]=wave
    checks={k:{p.stem:digest(p) for p in sorted((PRED/k).glob('*')) if p.is_file()} for k in ['masked','val']}
    output=dict(coefficients=receipt,grid=GRID,weights=weights,geometry=geometry,waves=out,hashes=checks)
    dest=HERE/'distill.json';tmp=dest.with_suffix('.partial');tmp.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n');tmp.replace(dest)
    print(coef,weights,[(k,v['actual']['specific']['calibrated']['real_to_public']['delta'],v['actual']['full']['calibrated']['real_to_public']['delta']) for k,v in out.items()],flush=True)


if __name__=='__main__':main()
