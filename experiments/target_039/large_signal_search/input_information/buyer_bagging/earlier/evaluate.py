"""Official full-NDCG replay of buyer-held-out specialization and compute controls."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from experiments.neural_fulltrain_20261117.compare import ordinal
from ....choice_expert.evaluate import centered, calibration
from ....cross_category_audience.evaluate import combine
from ....exact_covisits.recent.evaluate import arrays
from ....graph_tokens_full.evaluate import map_to_archive
from ....cross_source_stack.strong import CACHED, R02, WORK as STRONG
from ....target_guided_updates.evaluate import assess, compare, components, digest, official_scorer
from ....r02_tuning.run import write
from .common import SEEDS
from .run import WORK, HERE, split

NAMES=('production','bag0','bag1','bag2','full0','full1','full2','bag_mean','full_mean',
       'bag_weights','full_weights','full2pass','full_long')


def by_method(pack):
    values={k:pack[k] for k in NAMES if k not in ('bag_mean','full_mean')}
    for group in ('bag','full'):
        values[group+'_mean']=np.mean([values[group+str(k)] for k in range(3)],axis=0,dtype='f8').astype('f4')
    return values


def evaluate(z,fit,held):
    # The outer stage can use the local GPU while this official scorer stays on CPU.
    import torch
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    metadata={}
    nfeed=z['data'].feeds['feed_id'].to_numpy()
    scores={}
    for seed in SEEDS:
        path=WORK/f'seed-{seed}.npz'
        with np.load(path) as store:
            if not scores:
                rows=store['rows'];fold=store['row_fold']
            np.testing.assert_array_equal(rows,store['rows']);np.testing.assert_array_equal(fold,store['row_fold'])
            scores[seed]=by_method(store)
        metadata[str(seed)]=json.loads((WORK/f'seed-{seed}.json').read_text())
        rec=metadata[str(seed)]
        rec['predictions_sha256']=digest(path)
        rec['parent_sha256']=digest(R02/f'seed-{seed}/pretrained.pt')
        file=CACHED.get(seed,STRONG/f'r02-pretrained-{seed}-val.parquet')
        column='raw' if seed in CACHED else 'score'
        archived=pl.read_parquet(file,columns=['feed_id','item_id',column]).sort('feed_id','item_id')
        np.testing.assert_array_equal(archived['feed_id'].to_numpy(),z['feed'])
        np.testing.assert_array_equal(archived['item_id'].to_numpy(),z['it'])
        err=abs(archived[column].to_numpy()[rows]-scores[seed]['production'])
        assert err.mean()<.001 and np.quantile(err,.999)<.006
        rec['teacher_abs_error_to_existing_cpu']=dict(mean=float(err.mean()),q999=float(np.quantile(err,.999)),max=float(err.max()))
        rec['state_sha256']={path.name:digest(path) for path in sorted(WORK.glob(f'seed-{seed}-*.pt'))}
    f,i,y=(z[k][rows] for k in ('feed','it','y'))
    in_train=fold>=0;hold=~in_train
    np.testing.assert_array_equal(np.unique(f[hold]),np.sort(nfeed[held]))
    np.testing.assert_array_equal(np.unique(f[in_train]),np.sort(nfeed[fit]))
    st,n=components(f)
    init=[s['production'] for s in scores.values()]
    initial_ranks=np.mean([ordinal(f,i,raw) for raw in init],axis=0)
    archive=np.mean(init,axis=0,dtype='f8')
    anchor=centered(map_to_archive(ordinal(f,i,initial_ranks),archive,f,i),st,n)
    path=Path('/tmp/avito-choice-expert/validation-predictions-equal-42-666.parquet')
    single=pl.read_parquet(path)
    truth=z['raw'].select('feed_id','item_id','target')
    assert single.select(truth.columns).cast(truth.schema).equals(truth)
    personal=(single['direct'].to_numpy().astype('f8')-single['intrinsic'].to_numpy().astype('f8'))[rows]
    choice,coef=calibration(anchor,personal,y,f,in_train,st,n)
    keys,old,new=arrays('val')
    assert keys.cast(truth.drop('target').schema).equals(truth.drop('target'))
    base,witness=combine(choice,[old[rows],new[rows]],y,in_train,f)
    judge=official_scorer()
    rank_scores={};integrated={}
    for k in NAMES:
        preds=[s[k] for s in scores.values()]
        rank_scores[k]=ordinal(f,i,np.mean([ordinal(f,i,q) for q in preds],axis=0))
        changes=[map_to_archive(q,p,f,i).astype('f8')-p for q,p in zip(preds,init)]
        integrated[k]=(base.astype('f8')+np.mean(changes,axis=0)).astype('f4')
    np.testing.assert_array_equal(integrated['production'],base)
    tmp=WORK/'surrogate-early-writing.npz'
    np.savez(tmp,rows=rows,row_fold=fold,feed_id=f,item_id=i,prior=base,with_full2pass=integrated['full2pass'])
    tmp.replace(WORK/'surrogate-early.npz')
    ff,ii,yy=(q[hold] for q in (f,i,y))
    def summary(values):
        tests={k:assess(v[hold],ff,ii,yy,judge) for k,v in values.items()}
        return dict(ndcg={k:float(s['ndcg'].mean()) for k,s in tests.items()},
            versus={k:{q:compare(tests[k],tests[q],yy) for q in
                       ('production','full0','full_mean','full_weights','full2pass','full_long','bag0','bag_mean')
                       if q!=k} for k in ('bag0','bag_mean','bag_weights','full_mean','full_weights','full2pass')})
    held_result={'native_ensemble':summary(rank_scores),'fixed_surrogate':summary(integrated)}
    held_result['per_seed']={str(seed):{k:float(assess(v[hold],ff,ii,yy)['ndcg'].mean()) for k,v in a.items()}
                             for seed,a in scores.items()}
    ff,ii,yy=(q[in_train] for q in (f,i,y))
    oobserve={}
    for k in ('production','excluded','included_mean'):
        members=[]
        for s in scores.values():
            bag=np.stack([s[f'bag{g}'][in_train] for g in range(3)])
            take=bag[fold[in_train],np.arange(len(ff))]
            vals={'production':s['production'][in_train],'excluded':take,'included_mean':(bag.sum(0,dtype='f8')-take)/2}
            members.append(ordinal(ff,ii,vals[k]))
        v=ordinal(ff,ii,np.mean(members,axis=0))
        oobserve[k]=assess(v,ff,ii,yy,judge)
    oob=dict(ndcg={k:float(a['ndcg'].mean()) for k,a in oobserve.items()},excluded_vs_production=compare(oobserve['excluded'],oobserve['production'],yy),excluded_vs_included=compare(oobserve['excluded'],oobserve['included_mean'],yy))
    receipt=dict(fit=len(fit),held=len(held),fitting_keys_sha256=metadata['42']['training_ids_sha256'],
                 held_keys_sha256=metadata['42']['hold_ids_sha256'],known_user_overlap=0,seed_receipts=metadata,
                 choice_coefficients=coef,covisit_coefficients=witness,earlier=held_result,out_of_bag=oob)
    write(HERE/'results.json',receipt)
    for k in ('native_ensemble','fixed_surrogate'):
        print(k,held_result[k]['ndcg'],flush=True)
    print('oob',oob['ndcg'],flush=True)


if __name__=='__main__':
    from ....r02_tuning.run import setup
    z=setup()
    evaluate(z,*split(z))
