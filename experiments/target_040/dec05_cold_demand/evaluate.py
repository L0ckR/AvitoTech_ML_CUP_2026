"""Buyer-cross-fitted, chronological linear readout of content predictions on cold candidates."""
import gc
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ..dec04_readout.ridge import fisher,fit,score
from ..dec04_terminal.teacher import normalize
from ..dec04_stack import scores
from ..fdx_pilot import blend,verify
from ..fdx_pilot.adapt import temporal_split
from .features import OUT,FLAT,load

CACHE=Path('.cache/target040')
STRONG={
 'strict':(OUT.parent/'dec05_competitors/ep2',('control-oof-val.npy','control-temporal-val.npy','control-test.npy'),CACHE/'dec04_neural/e125/source-val.npy'),
 'historical':(OUT.parent/'dec05_gradient/e125',('historical-oof.npy','historical-temporal.npy','historical-test.npy'),CACHE/'fdx-pilot-all/fdx-val.npy')}
POLICIES={'status':np.arange(2),'meta':np.arange(10),'inductive':np.arange(18),'local':np.arange(22),
          'shuffled':np.r_[np.arange(18),np.arange(22,26)]}
STEP=.2
RIDGE=1.

def matrix(split,n):
    raw=np.load(OUT/f'{split}-features.npy',mmap_mode='r')
    # A separate slope on listings without a past impression distinguishes seen-but-unclicked from unseen listings.
    cols=np.column_stack([raw,raw[:,2:]*raw[:,1,None]]).astype('f4',copy=False)
    mean=cols.mean(0,dtype='f8').astype('f4')
    scale=cols.std(0,dtype='f8').clip(.015).astype('f4') if split=='val' else np.load(OUT/'scale.npy')
    if split=='val':np.save(OUT/'scale.npy',scale)
    cols-=mean;cols/=scale;np.clip(cols,-9,9,out=cols)
    return cols

def columns(arm):
    c=POLICIES[arm]
    return np.r_[c,c[c>=2]+24]

def run():
    val,group,keys=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),val,group,keys)
    y=labels['target'].to_numpy()
    n=val['M'].to_numpy().astype('i8')
    uid,feeds=val['user_id'].to_numpy(),val['feed_id'].to_numpy()
    buyer=np.where(uid>0,uid,-1-feeds.astype('i8'))
    un,ii=np.unique(buyer,return_inverse=True)
    folds=(np.random.default_rng(20261205).permutation(len(un))%5)[ii]
    tt,_,testkeys=blend.load_split(blend.FLAT,'test',scores.ALIGN['test'])
    tn=tt['M'].to_numpy().astype('i8')
    test_users=tt['user_id'].to_numpy()
    initial=np.zeros(len(n),bool); initial[temporal_split()[1]]=True
    masks={k:v for k,v in blend.wave_masks(val).items() if k in ('all','early','late')}
    if np.isin(uid[initial],uid[masks['early']|masks['late']][uid[masks['early']|masks['late']]>0]).any():raise ValueError('Early buyer leakage')
    if np.isin(uid[initial],test_users[test_users>0]).any():raise ValueError('Test buyer leakage')
    tune=masks['early']&~np.isin(uid,np.r_[test_users[test_users>0],uid[masks['late']&(uid>0)]])
    if tune.sum()!=2052:raise ValueError('Wrong early roster')
    x=matrix('val',n)
    report={'source':json.loads((OUT/'source.json').read_text()),'cold_model':json.loads((OUT/'model.json').read_text()),
            'ranker_step':STEP,'ridge':RIDGE,'target_fit':int(initial.sum()),'clean_early_tune':int(tune.sum()),'folds':5,
            'protocol':'Fixed step and ridge. Historical calibration uses source-only independent logits for nuisance. Crossfit excludes entire buyer from 7492 earlier slates. Early decides only whether/which predeclared candidate to release.',
            'anchors':{}}
    def official(v,mask_dict):
        return scores.official_report(labels,v,val,group,mask_dict)[0]
    for family,(path,files,proxy_path) in STRONG.items():
        anchor,forward=[normalize(np.load(path/f),n) for f in files[:2]]
        proxy=normalize(np.load(proxy_path),n)
        # Use the same fixed source-logit temperature in each readout and buyer fold.
        proxy=(proxy*.9).astype('f4')
        parts=[fisher(x,proxy,y,n,initial&(folds==k)) for k in range(5)]
        allstats=tuple(sum(p[j] for p in parts) for j in range(3))
        rec={'source_proxy':str(proxy_path),'anchor_files':list(map(str,[path/file for file in files])),
             'control_oof':official(anchor,masks),'control_forward':official(forward,{'early':masks['early'],'late':masks['late']}),
             'arms':{}}
        per0=score(n,y,anchor);per_t0=score(n,y,forward)
        outcome={}
        for arm in POLICIES:
            c=columns(arm)
            def w(st):
                h,g,a=st
                return STEP*fit((h[np.ix_(c,c)],g[c],a),len(c),RIDGE)
            fullw=w(allstats)
            temporal=forward+x[:,c]@fullw
            oof=anchor.copy()
            for k in range(5):
                keep=folds==k
                assert not np.intersect1d(buyer[keep],buyer[initial&~keep]).size
                wk=w(tuple(allstats[j]-parts[k][j] for j in range(3)))
                rows=keep[group]
                oof[rows]+=x[rows][:,c]@wk
            perf=score(n,y,oof);perf_t=score(n,y,temporal)
            e=official(temporal,{'early':masks['early'],'late':masks['late']})
            a=official(oof,{'all':masks['all']})['all']
            np.testing.assert_allclose([perf.mean(),perf_t[masks['late']].mean()],[a,e['late']],atol=1e-10)
            def pair(v,b,mask):
                return blend.pair(v[mask],b[mask],uid[mask],feeds[mask])
            result={'all_oof':a,'forward':e,'clean_early':float(perf_t[tune].mean()),'vs_anchor':{'all':pair(perf,per0,masks['all']),'late':pair(perf_t,per_t0,masks['late'])}}
            outcome[arm]=(oof,temporal,fullw,perf,perf_t)
            if arm=='shuffled':
                real=outcome['local']
                result['real_local_minus_shuffled']={'all':pair(real[3],perf,masks['all']),'late':pair(real[4],perf_t,masks['late'])}
            if arm=='inductive':
                prior=outcome['meta']
                result['vs_meta']={'all':pair(perf,prior[3],masks['all']),'late':pair(perf_t,prior[4],masks['late'])}
            if arm=='local':
                prior=outcome['inductive']
                result['vs_inductive']={'all':pair(perf,prior[3],masks['all']),'late':pair(perf_t,prior[4],masks['late'])}
            rec['arms'][arm]=result
            print(family,arm,a,e,flush=True)
        cand=max(('inductive','local'),key=lambda s:rec['arms'][s]['clean_early'])
        best_ctl=max(float(per_t0[tune].mean()),rec['arms']['meta']['clean_early'],rec['arms']['status']['clean_early'])
        rr=rec['arms'][cand]
        rec['selected_by_clean_early']=cand
        rec['selection_margin_over_best_metadata_or_anchor']=rr['clean_early']-best_ctl
        # The late/all follow-up must agree with the directional gain observed on the independent early wave.
        rec['release']=bool(rr['clean_early']>best_ctl and rr['all_oof']>rec['control_oof']['all'] and rr['forward']['late']>rec['control_forward']['late'])
        if rec['release']:
            xt=matrix('test',tn)
            full=normalize(np.load(path/files[2]),tn)+xt[:,columns(cand)]@outcome[cand][2]
            for tag,v in [('oof',outcome[cand][0]),('temporal',outcome[cand][1]),('test',full)]:np.save(OUT/f'{family}-{tag}.npy',v)
            rec['submission']=blend.serialize_submission(OUT/f'submission-{family}.parquet',full,testkeys,blend.TEMPLATE)
            del xt,full
        report['anchors'][family]=rec
        del outcome,parts
        gc.collect()
        for dest in (OUT/'results.json',Path(__file__).parent/'results.json'):dest.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':run()
