"""Historical lineage, external-only scoring and replacement of three archived arms."""
import itertools
import json
from pathlib import Path
import numpy as np
import polars as pl

from .infer import HERE,WORK,SEEDS,KEYS,write,digest,OOF,R02
from experiments.neural_hypotheses_20261117.h1.h1_features import group_folds
from experiments.target_039.large_signal_search.target_guided_updates.evaluate import assess,official_scorer,FIT_END,TUNE_END
from experiments.target_039.large_signal_search.graph_tokens_full.evaluate import map_to_archive
from experiments.target_039.large_signal_search.balanced_topic_trials.stage import current
from experiments.target_039.position_permutation.refit import train as native

SOURCE=Path('/tmp/avito-returned-listing/roster.npz')


def main():
    stored=pl.read_parquet(WORK/'keys.parquet')
    f=stored['feed_id'].to_numpy();i=stored['item_id'].to_numpy()
    start=np.r_[0,1+np.flatnonzero(f[1:]!=f[:-1])];size=np.diff(np.r_[start,len(f)])
    meta=pl.scan_parquet(str(native.VAL/'impressions/*.parquet')).select('feed_id','timestamp','user_id').collect().sort('feed_id')
    held=meta.filter(pl.col('timestamp')>FIT_END);old=meta.filter(pl.col('timestamp')<=FIT_END)
    np.testing.assert_array_equal(held['feed_id'],f[start])
    u=held['user_id'].to_numpy();tm=held['timestamp'].to_numpy()
    assert len(np.intersect1d(held['feed_id'],old['feed_id']))==0
    roster=pl.read_parquet(OOF/'folds.parquet').sort('feed_id')
    assert old.equals(roster.select(old.columns))
    grp=group_folds(old['feed_id'],old['user_id'])
    for field,values in zip(('fold','user_group'),grp):
        np.testing.assert_array_equal(roster[field].to_numpy(),values)
    adapt=old['user_id'].to_numpy();fold=roster['fold'].to_numpy()
    source=np.load(SOURCE)
    hist=source['uid'];assert len(hist)==3151208 and source['time'].max()<old['timestamp'].min()
    known=(u>0); prior=known&np.isin(u,hist)
    adapt_seen=known&np.isin(u,adapt)
    early=(tm<=TUNE_END);later=~early
    tune_uid_seen=known&np.isin(u,u[early&known]); no_all=known&~prior&~adapt_seen
    masks={}
    exposure={}
    for tag,win in [('early',early),('late',later)]:
        masks[tag]=win
        masks[tag+'_new_adaptation_known']=win&known&~adapt_seen
        masks[tag+'_new_production_and_adaptation_known']=win&no_all
        if tag=='late':masks['late_also_absent_from_early_tune_known']=win&no_all&~tune_uid_seen
        exposure[tag]=dict(feeds=int(win.sum()),known=int((win&known).sum()),anonymous=int((win&~known).sum()),
            in_adaptation=int((win&adapt_seen).sum()),in_production=int((win&prior).sum()),
            production_and_adaptation_overlap=int((win&prior&adapt_seen).sum()),
            known_in_early_tune=int((win&tune_uid_seen).sum()),
            known_fit_contacts_by_fold={str(j):int((win&known&np.isin(u,adapt[fold!=j])).sum()) for j in range(3)})
    report=json.loads((OOF/'run.json').read_text());lineage=json.loads((HERE/'lineage.json').read_text())
    norm_names=lineage['seeds']['42']['input_names']
    for seed in SEEDS:
        old_report=json.loads((R02/f'seed-{seed}'/'run.json').read_text())
        m=lineage['seeds'][str(seed)]
        assert old_report['selected_epoch']==m['epoch']==report['seed_epochs'][str(seed)]
        assert old_report['pretraining']['history'][-1]['counts']['feeds']==len(hist)
        assert old_report['protocol']['tune_feeds']==2069
        assert m['input_names']==norm_names
        for j in range(3):
            h=next(v for v in report['oof'] if v['seed']==seed and v['fold']==j)
            assert h['production_checkpoint_sha256']==m['pretrain']['sha256']
            assert h['held_feeds']==int(np.sum(fold==j)) and h['train_feeds']==int(np.sum(fold!=j))
    normorigin=Path('neural_train.py')
    provenance={'pretrain_population_sha':digest(SOURCE),'pretrain_raw_feeds':len(hist),
                'pretrain_raw_max_timestamp':int(source['time'].max()),'fit_min_timestamp':old['timestamp'].min(),
                'fit_feeds':len(old),'fold_sizes':np.bincount(fold).tolist(),'pairwise_fit_overlap':{
                   f'{a}-{b}':int(np.sum((fold!=a)&(fold!=b))) for a,b in itertools.combinations(range(3),2)},
                'fold_known_buyers':{str(j):len(np.unique(adapt[(fold==j)&(adapt>0)])) for j in range(3)},
                'wave_contacts':exposure,'code_hashes':{str(p):digest(p) for p in [
                    normorigin,Path('experiments/neural_hypotheses_20261117/h1/run.py'),OOF/'run.json',OOF/'folds.parquet']}}
    write(HERE/'provenance.json',provenance)
    keys,b=current()
    krow=np.isin(keys['feed_id'].to_numpy(),f[start])
    assert stored.equals(keys.filter(krow).cast(stored.schema))
    b=b[krow]
    streams={}
    archives={}
    y=None
    for seed in SEEDS:
        saved=pl.read_parquet(R02/f'seed-{seed}'/'validation_predictions.parquet').sort(KEYS)
        assert stored.equals(saved.select(KEYS).cast(stored.schema))
        if y is None:y=saved['target'].to_numpy()
        else:np.testing.assert_array_equal(y,saved['target'].to_numpy())
        archive=saved['score'].to_numpy()
        archives[seed]=archive
        vals={arm:np.load(WORK/f'{seed}-{arm}.npy') for arm in ['full','fold0','fold1','fold2','soup']}
        vals['logit']=np.mean([vals[f'fold{j}'] for j in range(3)],axis=0,dtype='f8').astype('f4')
        streams[seed]=vals
    def pack(a):return assess(a,f,i,y)
    def summary(trial,reference,scope):
        rows=np.repeat(scope,size)
        a=trial['top'][scope];r=reference['top'][scope]
        diff=(trial['ndcg']-reference['ndcg'])[scope]
        deep=(y>0)&(reference['rank']>30);lost=(y>0)&(reference['rank']<=10)
        return dict(ndcg=float(trial['ndcg'][scope].mean()),delta=float(diff.mean()),helped=int((diff>1.e-12).sum()),
            harmed=int((diff< -1.e-12).sum()),top1_helped=int((y[a]>y[r]).sum()),top1_harmed=int((y[a]<y[r]).sum()),
            top1_changed=int((a!=r).sum()),deep_to10=int((rows&deep&(trial['rank']<=10)).sum()),
            top10_to_deep=int((rows&lost&(trial['rank']>30)).sum()))
    out={'coverage':{k:{'feeds':int(g.sum()),'rows':int(size[g].sum()),'positives':int(y[np.repeat(g,size)].sum())} for k,g in masks.items()},
         'standalone':{},'replacement':{},'numerics':{},'verified':{}}
    def across(trial,reference):return {name:summary(trial,reference,keep) for name,keep in masks.items()}
    for seed,vv in streams.items():
        ref=pack(vv['full']);orig=pack(archives[seed])
        within=vv['full'].astype('f8')-archives[seed]
        out['numerics'][str(seed)]={'raw_max_error':float(abs(within).max()),'raw_rms_error':float(np.sqrt(np.mean(within**2))),
            'raw_equal':int((within==0).sum()),'replay_to_archive':across(ref,orig),'positive_rank_changed':int(((ref['rank']!=orig['rank'])&(y>0)).sum()),
            'logit_minus_soup_rms':float(np.sqrt(np.mean((vv['logit'].astype('f8')-vv['soup'])**2)))}
        out['standalone'][str(seed)]={name:across(pack(score),ref) for name,score in vv.items()}
    ave={k:np.mean([streams[s][k] for s in SEEDS],axis=0,dtype='f8').astype('f4') for k in ['full','logit','soup']}
    sf=pack(ave['full'])
    out['standalone']['three_seed_logit_mean']={k:across(pack(v),sf) for k,v in ave.items()}
    rb=pack(b);judge=official_scorer()
    for kr in ['logit','soup','full']:
        adjusted={}; unmoved={}
        for seed,v in streams.items():
            a=archives[seed]
            aligned=(a.astype('f8')+(v[kr].astype('f8')-v['full'])).astype('f4')
            adjusted[seed]=(map_to_archive(aligned,a,f,i).astype('f8')-a)/3
            unmoved[seed]=(map_to_archive(v[kr],a,f,i).astype('f8')-a)/3
        for who in [(s,) for s in SEEDS]+[SEEDS]:
            names='all' if len(who)>1 else str(who[0])
            plus=sum(adjusted[s] for s in who);ours=sum(unmoved[s] for s in who)
            for dose in (1.,.5):
                key=f'{names}_{kr}_{dose:g}'
                a=(b.astype('f8')+dose*plus).astype('f4');aa=pack(a)
                out['replacement'][key]=across(aa,rb)
                if names=='all' and dose==1:
                    differences=across(pack((b.astype('f8')+ours).astype('f4')),aa)
                    out['numerics'][key+'_without_machine_correction']=differences
                    for tag in ['early','late']:
                        rows=np.repeat(masks[tag],size)
                        verified=assess(a[rows],f[rows],i[rows],y[rows],judge)['summary']
                        out['verified'][key+'_'+tag]=verified
                        assert abs(verified['ndcg']-out['replacement'][key][tag]['ndcg'])<1e-12
                if kr=='full':np.testing.assert_array_equal(a,b)
    write(HERE/'results.json',out)
    print({k:{t:round(x[t]['delta'],8) for t in ['early','late','late_also_absent_from_early_tune_known']} for k,x in out['replacement'].items() if k.startswith('all')},flush=True)


if __name__=='__main__':main()
