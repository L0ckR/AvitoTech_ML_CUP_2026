"""Choose all aggregation temperatures and the winning form on bounded source only."""
import json
from zipfile import ZipFile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import polars as pl
from ..fdx_pilot import blend, verify
from ..fdx_pilot.train import training_indices
from ..dec04_shift import sample
from ..dec04_stack import scores
from ..dec04_exposure import fit
from ..dec05_gradient.select import take_rows,sha
from .aggregate import select_recipe,log_targets,prepare,FORMS,label_loss

OUT=fit.OUT.parent/'dec05_soft_targets'
OLD=Path('.cache/target040/fdx-20pct')
NEW=Path('.cache/target040/dec04_neural')
NATIVE=OUT.parent/'dec04_native'
SEED=512137
MEMBERS={'e125_ep2':NEW/'e125-checkpoints/source-val.npy','e125_density_covis':NEW/'e125-density/density-covis/source-val.npy',
         'e125_epoch5':NEW/'e125/source-val.npy','native_exam':NATIVE/'exam-adapted/early-val.npy',
         'native_warm_control':NATIVE/'warm-covis/control-val.npy','native_warm_covis':NATIVE/'warm-covis/covis-val.npy'}

def nll_pair(current,base,users,feeds):
    p=blend.pair(current,base,users,feeds)
    return {'delta_nll':p['delta_ndcg'],'cluster_bootstrap_ci95':p['cluster_bootstrap_ci95'],
            'lower_nll_feeds':p['worse_feeds'],'higher_nll_feeds':p['better_feeds']}

def save_report(report):
    for path in (OUT/'results.json',Path(__file__).parent/'results.json'):path.write_text(json.dumps(report,indent=2)+'\n')

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    t=pl.read_parquet(fit.FLAT/'train/feeds.parquet')
    uid=t['user_id'].to_numpy();time=t['timestamp'].to_numpy()
    full=training_indices(len(t),630242,20261202)
    manifest=json.loads((OLD/'settings.json').read_text())
    if sha(full)!=manifest['feed_indices_sha256']:raise ValueError('Wrong legacy packed roster')
    baseline=np.load(OLD/'baseline-train.npy','r');teacher=np.load(OLD/'teacher-train.npy','r')
    alln=t['M'].to_numpy()[full].astype('i8');packed=alln.cumsum()-alln
    if len(teacher)!=len(baseline) or len(teacher)!=alln.sum() or len(teacher)!=manifest['candidate_rows']:raise ValueError('Wrong teacher rows')
    with np.load(sample.DETECTOR) as archive:np.testing.assert_array_equal(full[:-1],archive['roster'])
    with np.load(sample.OUT/'density.npz') as ds:candidate=ds['ids'][ds['prandom']>=.8]
    nf=32768
    sel=np.sort(np.random.default_rng(SEED).choice(candidate,nf,replace=False))
    if not np.isin(sel,full[:-1]).all():raise ValueError('Escaped bounded roster')
    cutoff=time[sel[int(.65*nf)]]
    later=time[sel]>=cutoff;us=uid[sel];forbidden=us[later&(us>0)]
    initial=(~later)&~np.isin(us,forbidden)
    idx=sel[initial|later];hist=initial[initial|later];hold=~hist
    val,_,_=blend.load_split(fit.FLAT,'val',scores.ALIGN['val'])
    test_u=pl.read_parquet(fit.FLAT/'test/feeds.parquet',columns=['user_id'])['user_id'].to_numpy()
    eval_u=np.r_[val['user_id'].to_numpy(),test_u]
    if np.isin(uid[idx],eval_u[eval_u>0]).any() or time[idx[hist]].max()>=time[idx[hold]].min():raise ValueError('Time or buyer leakage')
    q=np.searchsorted(full,idx);np.testing.assert_array_equal(full[q],idx)
    n=alln[q];r=take_rows(packed[q],n)
    raw=np.stack([baseline[r],teacher[r]])
    # This is the only access to source labels. Removed crossing buyer slates are never indexed.
    target_rows=take_rows(t['cand_off'].to_numpy()[idx],n)
    target=np.load(fit.FLAT/'train/cand_target.npy','r')[target_rows]
    rr=np.repeat(hist,n)
    selrec=select_recipe(raw[:,rr],n[hist],target[rr])
    trials={key:{'form':key,'temperature':values['temperature']} for key,values in selrec['trials'].items()}
    trials.update({key+'-T1':{'form':key,'temperature':1.} for key in FORMS})
    def aggregate_set(data,n,labels,recipes):
        block=prepare(data,n)
        result={}
        for name,recipe in recipes.items():
            probs=log_targets(block,**recipe)
            result[name]=(probs,label_loss(probs,labels,block[-1]))
        return result
    held=aggregate_set(raw[:,~rr],n[hold],target[~rr],trials)
    feeds=t['feed_id'].to_numpy()[idx[hold]];hu=uid[idx[hold]]
    def describe(parts):
        h=parts[~np.isnan(parts)]
        return dict(nll=float(h.mean()),clicked_feeds=len(h))
    audit={k:describe(p) for k,(lp,p) in held.items()}
    active=np.isfinite(held['raw_logits-T1'][1])
    winner=selrec['form']
    dif={k:nll_pair(held[winner][1][active],held[k][1][active],hu[active],feeds[active]) for k in ('raw_logits-T1','z_logits-T1','z_logits')}
    report={'source':{'sampled_feeds':nf,'eligible_high_random':len(candidate),'probability_threshold':.8,'fit_feeds':int(hist.sum()),
                      'holdout_feeds':int(hold.sum()),'read_label_rows':len(target),'fit_label_rows':int(rr.sum()),
                      'removed_crossing_buyer_feeds':int((~(initial|later)).sum()),'time_boundary_seconds':int(cutoff),
                      'common_roster_sha':sha(full[:-1]),'fit_sha':sha(idx[hist]),'hold_sha':sha(idx[hold]),'in_sample_for_original_teachers':True,
                      'stratification':'randomized-position posterior; equal weight per clicked slate','fit_recipe':selrec,
                      'holdout':audit,'paired_nll_winner_minus_ref':dif},'evaluation':{}}
    report['official_scorer_sha256']=scores.validation.organizer_scorer(scores.C/'baseline.zip')[1]
    with ZipFile(scores.C/'baseline.zip') as archive:
        (OUT/'calculate_metrics.py').write_bytes(archive.read('calculate_metrics.py'))
    report['official_scorer_file']=str(OUT/'calculate_metrics.py')
    np.savez(OUT/'calibration-ids.npz',fit_absolute_fidx=idx[hist],held_absolute_fidx=idx[hold])
    (OUT/'recipe.json').write_text(json.dumps(trials[winner],indent=2)+'\n')
    save_report(report)
    print('source',winner,selrec['temperature'],audit[winner],audit['z_logits-T1'],audit['raw_logits-T1'],flush=True)
    tab,g,keys=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),tab,g,keys)
    vn=tab['M'].to_numpy().astype('i8');yy=lab['target'].to_numpy()
    masks={k:v for k,v in blend.wave_masks(tab).items() if k in ('all','late')}
    originals={k:OLD/f'{k}-val.npy' for k in ('baseline','teacher')}
    sets={'legacy2':originals,'fresh6':MEMBERS}
    users=tab['user_id'].to_numpy();feeds=tab['feed_id'].to_numpy()
    for family,paths in sets.items():
        vals=np.stack([np.load(path,mmap_mode='r') for path in paths.values()])
        result=aggregate_set(vals,vn,yy,trials);metrics={}
        for row,(lp,l) in result.items():
            rawscore=lp.astype('f4')
            off=scores.official_report(lab,rawscore,tab,g,masks)[0]
            vals_per=scores.pack(rawscore,yy,tab,masks['all'])
            np.testing.assert_allclose([off[k] for k in masks],[vals_per[m].mean() for m in masks.values()],rtol=0,atol=1e-10)
            metrics[row]={k:{'ndcg':off[k],**describe(l[m])} for k,m in masks.items()}
        pair={}
        for name in ('raw_logits-T1','z_logits-T1'):
            pu,lr=result[winner];base,lo=result[name];pa=scores.pack(pu.astype('f4'),yy,tab,masks['all']);pb=scores.pack(base.astype('f4'),yy,tab,masks['all'])
            pair[name]={}
            for ke,m in masks.items():
                ok=m&np.isfinite(lr)
                pair[name][ke]={'nll_difference':nll_pair(lr[ok],lo[ok],users[ok],feeds[ok]),
                                'ndcg_difference':blend.pair(pa[m],pb[m],users[m],feeds[m])}
        report['evaluation'][family]={'members':{k:str(v) for k,v in paths.items()},'metrics':metrics,'source_selected_versus':pair}
        save_report(report)
        print(family,'selected',winner,metrics[winner],'raw1',metrics['raw_logits-T1'],'z1',metrics['z_logits-T1'],flush=True)
if __name__=='__main__':main()
