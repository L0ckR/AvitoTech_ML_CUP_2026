"""Frozen personal scoring on observed choices and complete chronological target slates."""
import argparse
import numpy as np
from .model import WORK,BASE,ARMS,TAGS,save,load
from .adapt import SPECS
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,official_scorer
from ...exact_covisits.revealed_anchor_choice.attributes.evaluate import fit_slate


def hashed(ids):
    return (ids.astype('u8')*np.uint64(11400714819323198485)>>np.uint64(61))==0


def source(arms,train_ids):
    out={}
    for tag in TAGS[:-1]:
        d=load(tag);arrays={a:np.load(WORK/(tag+'-'+a+'.npy')).astype('f8') for a in arms}
        h=np.load(WORK/(tag+'-real-context.npy'))
        present=d['candvalid'].astype(bool)&(h[d['ctx']]!=0).any(1)
        cold=~np.isin(d['item'],train_ids)
        panels={'all':np.ones(len(present)//4,bool),'all_four_vectors':present.reshape(-1,4).all(1),
                'both_ids_unseen':cold.reshape(-1,4).all(1),'both_ids_hashed_out':hashed(d['item']).reshape(-1,4).all(1)}
        results={}
        for key,use in panels.items():
            if not use.any():continue
            rr={}
            for a,v in arrays.items():
                x=v.reshape(-1,4)[use]
                pair=x[:,0::2]-x[:,1::2];m=pair.sum(1)
                def score(x):
                    return dict(n=x.size,correct=int((x>0).sum()),wrong=int((x<0).sum()),ties=int((x==0).sum()),
                                accuracy=float(((x>0)+.5*(x==0)).mean()))
                rr[a]={'assignment':score(m),'within_buyer':score(pair)}
            results[key]=dict(n=int(use.sum()),models=rr)
        out[tag]=results
    return out


def centered(x,st,n):
    return x-np.repeat(np.add.reduceat(x,st,axis=0)/n[:,None],n,axis=0)


def positive_parts(new,old,y,cold,st,n):
    weight=1/np.log2(np.arange(n.max())+2);istar=np.r_[0.,np.cumsum(weight)][np.add.reduceat(y,st).astype('i4')]
    pos=y>0;d=(weight[new['rank']-1]-weight[old['rank']-1])*y/np.repeat(istar,n)
    return dict(unseen_contribution=float(d[cold].sum()/len(st)),seen_contribution=float(d[~cold].sum()/len(st)),
                unseen_positives_climbed=int((pos&cold&(new['rank']<old['rank'])).sum()),
                unseen_positives_fell=int((pos&cold&(new['rank']>old['rank'])).sum()))


def official(arms,primary,train_ids):
    d,b,fit,meta=make_baseline();f,i,y,t=(d[k] for k in ('f','i','y','t'));b=b.astype('f8');st,n=components(f)
    z=load('val');np.testing.assert_array_equal(f,z['feed']);np.testing.assert_array_equal(i,z['item'])
    matrix=np.column_stack([np.load(WORK/('val-'+a+'.npy')) for a in arms]).astype('f8')
    x=centered(matrix,st,n);cos=x[:,arms.index('cosine')];main=x[:,arms.index(primary)];cold=~np.isin(i,train_ids)
    def dot(a,b):
        return float((np.add.reduceat(a*b,st)[fit[st]]/n[fit[st]]).mean())
    projection=dot(main,cos)/max(1e-12,dot(cos,cos))
    feats={arm:x[:,j] for j,arm in enumerate(arms)}
    feats[primary+'_above_cosine']=main-projection*cos
    w={};scale={};pred={}
    for a,v in feats.items():
        scale[a]=max(1e-9,np.sqrt(dot(v,v)))
        w[a]=float(fit_slate(f[fit],y[fit],b[fit],v[fit,None]/scale[a])[0])
        pred[a]=v*w[a]/scale[a]
    for arm in arms:
        if arm not in (primary,'cosine'):
            pred[arm+'_dose_of_'+primary]=feats[arm]*w[primary]/scale[primary]
    # Frozen-coefficient personal effect restricted to exact candidates whose raw
    # ID was absent from ALL pretraining roles (focal and reference).
    pred[primary+'_unseen_only']=pred[primary]*cold
    cal=d['prior'];grid=(0.,.5,1.)
    choice={}
    for a,v in pred.items():
        if a.endswith('_dose_of_'+primary) or a.endswith('_unseen_only'):continue
        q=[assess((b[cal]+w*v[cal]).astype('f4'),f[cal],i[cal],y[cal])['ndcg'].mean() for w in grid]
        choice[a]=grid[int(np.argmax(q))]
    for a in pred:
        if a not in choice:choice[a]=choice[primary]
    judge=official_scorer();out={}
    h=np.load(WORK/'val-real-context.npy')
    active=z['candvalid'].astype(bool)&(h[z['ctx']]!=0).any(1)
    for tag,mask in dict(fit=fit,cal=cal,early=(t>FIT_END)&(t<=TUNE_END),late=t>TUNE_END).items():
        q,ii,yy,b0=f[mask],i[mask],y[mask],b[mask];cc=cold[mask];valid=active[mask];g,sz=components(q)
        baseline=assess(b0.astype('f4'),q,ii,yy,judge)
        result={}
        for mode in ('primary','unit'):
            rank={}
            for a,v in pred.items():
                dose=choice[a] if mode=='primary' else 1.
                r=baseline if not dose else assess((b0+dose*v[mask]).astype('f4'),q,ii,yy,judge)
                rank[a]=r
            compare_to={a:dict(**compare(r,baseline,yy),**positive_parts(r,baseline,yy,cc,g,sz)) for a,r in rank.items()}
            contrasted={a:compare(rank[primary],rank[a],yy) for a in arms if a!=primary}
            result[mode]=dict(versus_base=compare_to,real_versus_controls=contrasted)
        out[tag]=dict(feeds=len(g),rows=len(q),positives=int(yy.sum()),from_both_public_banks_base=float(baseline['ndcg'].mean()),
            known_context_and_item=int(valid.sum()),covered_positives=int((valid&(yy>0)).sum()),unseen_candidates=int(cc.sum()),
            unseen_positives=int((cc&(yy>0)).sum()),unseen_active_candidates=int((valid&cc).sum()),
            unseen_active_positives=int((valid&cc&(yy>0)).sum()),scores=result)
    return dict(fit_rows=int(fit.sum()),rms=scale,signed_coefficients=w,cosine_projection=projection,dose=choice,waves=out)


def main(mode):
    with np.load(WORK/'train.npz') as z:ids=np.union1d(z['item'],z['refitem'])
    if mode=='pretrain':arms=(*ARMS,'real_foreign','cosine');primary='real'
    else:
        arms=('adapt_from_real','adapt_from_owner_sham','adapt_from_init','adapt_sham_targets','real','cosine');primary='adapt_from_real'
        # Treat even a reference item in the supervised adaptation as seen.
        with np.load('/tmp/avito-display-response/transfer-train.npz') as zz:
            ids=np.union1d(ids,np.union1d(zz['item'],zz['refitem']))
    save(mode+'-source.json',source(arms,ids))
    save(mode+'-official.json',official(arms,primary,ids))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('pretrain','adapt'));main(p.parse_args().mode)
