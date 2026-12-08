"""Fixed-round, equal-slate LambdaMART comparison with buyer-cross-fitted donor selection."""
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np

from ..dec04_exposure import fit
from ..dec04_shift.rank import train_model
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify
from ..fdx_pilot.adapt import temporal_split
from .select import ARM_SIZE, OUT, buyer_fold, take_rows

REPORT = Path(__file__).parent
ARMS = ('uniform','density','align-full','joint-full','align-fold0','align-fold1','joint-fold0','joint-fold1')
BASES = ('uniform','density','align','joint')


def train():
    with np.load(OUT/'source.npz') as archive:
        data = dict(archive)
    info = json.loads((OUT/'source-info.json').read_text())
    matrix = np.load(OUT/'features.npy',mmap_mode='r')
    membership = np.load(OUT/'arms.npz')
    val, eligible, _ = temporal_split()
    fold = buyer_fold(val['user_id'].to_numpy(),val['feed_id'].to_numpy(),2)
    starts = data['n'].cumsum()-data['n']
    for arm in ARMS:
        sel = membership[arm]
        loc = np.searchsorted(data['ids'],sel)
        np.testing.assert_array_equal(data['ids'][loc],sel)
        if len(np.unique(sel))!=ARM_SIZE or not data['pool'][loc].all():
            raise ValueError(f'Bad source panel for {arm}')
        if not (OUT/f'{arm}-fit.json').exists():
            n=data['n'][loc]
            r=take_rows(starts[loc],n)
            x=matrix[r]
            print('training',arm,len(loc),len(r),flush=True)
            train_model(arm,x,n,data['y'][r],data['prob'][loc],data['pos'][r],info,OUT)
            del x,r
            gc.collect()
        model=lgb.Booster(model_file=str(OUT/f'{arm}.lgb'))
        for split in (('val',) if 'fold' in arm else ('val','test')):
            dest=OUT/f'{arm}-{split}.npy'
            if dest.exists():
                continue
            xx,vi,rr=fit.matrix(split)
            alln=np.diff(rr['starts'])
            if 'fold' in arm:
                ids=eligible[fold[eligible]==int(arm[-1])]
                n=alln[ids]
                rows=take_rows(rr['starts'][ids],n)
                inputs=fit.prepare_x(xx[rows],vi)
            else:
                n=alln
                inputs=fit.prepare_x(xx,vi)
            pred=model.predict(inputs,num_threads=3).astype('f4')
            if not np.isfinite(pred).all():
                raise ValueError(f'Nonfinite scores {arm} {split}')
            np.save(dest,normalize(pred,n))
            del inputs,xx,rr
            gc.collect()
            print('scored',arm,split,len(pred),flush=True)
        if 'fold' not in arm:
            pred=np.load(OUT/f'{arm}-val.npy')
            n=val['M'].to_numpy()
            masks=blend.wave_masks(val)
            y=np.load(blend.FLAT/'val'/'cand_target.npy')
            p=scores.pack(pred,y,val,masks['all'])
            print('forward',arm,{m:float(p[masks[m]].mean()) for m in ['early','late']},flush=True)


def evaluate():
    val,group,keys=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),val,group,keys)
    masks={k:v for k,v in blend.wave_masks(val).items() if k in ('all','early','late')}
    n=val['M'].to_numpy().astype('i8')
    y=labels['target'].to_numpy()
    users,feeds=val['user_id'].to_numpy(),val['feed_id'].to_numpy()
    _,eligible,_=temporal_split()
    fold=buyer_fold(users,feeds,2)
    starts=n.cumsum()-n
    tst,_,testkeys=blend.load_split(blend.FLAT,'test',scores.ALIGN['test'])
    tn=tst['M'].to_numpy().astype('i8')
    def official(v):
        return scores.official_report(labels,v,val,group,masks)[0]
    def per(v):
        return scores.pack(v,y,val,masks['all'])
    def differences(a,b):
        return {name:blend.pair(a[keep],b[keep],users[keep],feeds[keep])
                for name,keep in masks.items() if name!='early'}
    report={'selection':json.loads((OUT/'selection.json').read_text()),'rounds_per_arm':144,'arms':{},'blends':{}}
    predictions={}
    per_feed={}
    for arm in BASES:
        trained=arm+'-full' if arm in ('align','joint') else arm
        temporal=np.load(OUT/f'{trained}-val.npy')
        oof=temporal.copy()
        if arm!=trained:
            for k in (0,1):
                ids=eligible[fold[eligible]==k]
                oof[take_rows(starts[ids],n[ids])]=np.load(OUT/f'{arm}-fold{k}-val.npy')
        test=np.load(OUT/f'{trained}-test.npy')
        np.save(OUT/f'{arm}-oof-val.npy',oof)
        np.save(OUT/f'{arm}-temporal-val.npy',temporal)
        if arm!=trained:np.save(OUT/f'{arm}-test.npy',test)
        predictions[arm]=(oof,temporal,test)
        per_feed[arm]=per(oof)
        waves=official(oof)
        np.testing.assert_allclose([per_feed[arm][mask].mean() for mask in masks.values()],list(waves.values()),atol=2e-6)
        report['arms'][arm]={'oof':waves}
        for ref in ('uniform','density'):
            if ref!=arm and ref in per_feed:
                report['arms'][arm][f'vs_{ref}']=differences(per_feed[arm],per_feed[ref])
        print('oof',arm,report['arms'][arm],flush=True)

    parents={'strict':OUT.parent/'dec04_ensemble/strict-first-native',
             'historical':OUT.parent/'dec04_ensemble/historical'}
    for family,folder in parents.items():
        anchor=tuple(normalize(np.load(folder/file),size) for file,size in
                     [('oof-val.npy',n),('temporal-val.npy',n),('test.npy',tn)])
        anchor_per=per(anchor[0])
        entry={'anchor_oof':official(anchor[0]),'forward_late_anchor':official(anchor[1])['late'],'weights':{}}
        # Fixed 1/8 addition tests every equal-budget arm at the same blend weight.
        for arm in BASES:
            v,f,t=(.875*old+.125*new for old,new in zip(anchor,predictions[arm]))
            p=per(v);pf=per(f);late=masks['late']
            entry['weights'][arm]={'weight':.125,'oof':official(v),'vs_anchor':differences(p,anchor_per),
                                   'forward_late':official(f)['late'],'late_vs_anchor':blend.pair(pf[late],per(anchor[1])[late],users[late],feeds[late])}
            if arm=='joint':
                for suffix,array in [('oof-val',v),('temporal-val',f),('test',t)]:
                    np.save(OUT/f'{family}-joint-{suffix}.npy',array)
                entry['submission']=blend.serialize_submission(OUT/f'submission-{family}-joint.parquet',t,testkeys,blend.TEMPLATE)
        report['blends'][family]=entry
        print('fixed-blend',family,{s:d['oof'] for s,d in entry['weights'].items()},flush=True)
    for arm in ('align','joint'):
        report['arms'][arm]['submission']=blend.serialize_submission(OUT/f'submission-{arm}.parquet',predictions[arm][2],testkeys,blend.TEMPLATE)
    for dest in (OUT/'results.json',REPORT/'results.json'):
        dest.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    train()
    evaluate()
