"""Verify archive lineage and construct the consensus independently of labels."""
from pathlib import Path
import json
import numpy as np
import polars as pl

from ..organic_choices.evaluate import baselines, CHOICE
from ..choice_expert.evaluate import FIT_END, OOF, R02, SEEDS, components, calibration
from ...learner.fit import PREPARED

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-deep-residual')
KEYS=['feed_id','item_id']
TREES=Path('/tmp/avito-feature-set-039/trees.parquet')


def source(path,keys,cols):
    t=pl.read_parquet(path,columns=[*KEYS,*cols]).sort(KEYS)
    assert t.select(KEYS).cast(keys.schema).equals(keys),path
    return t.select(cols)


def ranks(feed,item,score):
    st,sz=components(feed)
    order=np.lexsort((item,-score,feed))
    out=np.empty(len(score),'i4')
    out[order]=np.arange(len(order))-np.repeat(st,sz)+1
    return out


def build():
    raw,eligible,oldanchor,baseline,_=baselines()
    f,item,y,t,uid=(raw[k].to_numpy() for k in ('feed_id','item_id','target','timestamp','user_id'))
    st,sz=components(f)
    old=t<=FIT_END
    r02=np.zeros(len(raw),'f4')
    cb=np.empty_like(r02)
    keys=raw.select(KEYS)
    for seed in SEEDS:
        r02[old]+=source(OOF/f'oof_nn_seed-{seed}.parquet',keys.filter(old),['score'])['score'].to_numpy()/len(SEEDS)
        r02[~old]+=source(R02/f'seed-{seed}/validation_predictions.parquet',keys.filter(~old),['score'])['score'].to_numpy()/len(SEEDS)
    cb[old]=source(OOF/'oof_catboost.parquet',keys.filter(old),['score'])['score'].to_numpy()
    cb[~old]=source(TREES,keys,['catboost'])['catboost'].to_numpy()[~old]
    choice=source(CHOICE/'validation-predictions-equal-42-666.parquet',keys,['direct','intrinsic','donor'])
    direct,intrinsic,donor=(choice[k].to_numpy() for k in choice.columns)
    cutoff=int(np.quantile(t[st][eligible[st]],.65,method='lower'))
    calibration_mask=eligible&(t>cutoff)
    train=eligible&(t<=cutoff)&~((uid>0)&np.isin(uid,np.unique(uid[calibration_mask&(uid>0)])))
    assert not np.intersect1d(uid[train&(uid>0)],uid[calibration_mask&(uid>0)]).size
    strong,g=calibration(oldanchor.astype(float),direct.astype(float)-intrinsic,y,f,train,st,sz)
    # The original release scale is shared across official waves. Inner fitting cannot access the later OOF labels.
    anchor=baseline['choice_release'].copy()
    anchor[old]=strong[old]
    frame=keys.with_columns(feed_size=pl.Series(np.repeat(sz,sz).astype('f4')))
    policy=np.ones(len(f),bool)
    for name,values in [('r02',r02),('catboost',cb),('direct',direct),('release',anchor),('intrinsic',intrinsic),('donor',donor)]:
        rank=ranks(f,item,values)
        if name in ('r02','catboost','direct','release'):policy&=rank>=31
        frame=frame.with_columns(pl.Series(name+'_value',values.astype('f4')),pl.Series(name+'_rank',rank))
    frame=frame.with_columns(pl.Series('support',policy))
    counts={}
    for k,mask in [('train65',train),('cal35',calibration_mask),('all7533',eligible)]:
        mask=mask[st];a=np.add.reduceat(policy.astype(int),st);z=np.add.reduceat((policy&(y>0)).astype(int),st)
        counts[k]={'feeds':int(mask.sum()),'supported_feeds':int((mask&(a>0)).sum()),'dark_candidates':int(a[mask].sum()),
                   'dark_positives':int(z[mask].sum()),'feeds_with_dark_positives':int((mask&(z>0)).sum())}
    WORK.mkdir(exist_ok=True)
    (HERE/'training-support.json').write_text(json.dumps({'counts':counts,'inner_cutoff':cutoff,'train_choice_weight':g},indent=2)+'\n')
    frame.write_parquet(WORK/'consensus.parquet')
    np.savez(WORK/'context.npz',feed=f,item=item,target=y,ts=t,uid=uid,eligible=eligible,inner=train,cal=calibration_mask,
             starts=st,sizes=sz,anchor=anchor,release=baseline['choice_release'])
    print(counts,flush=True)


if __name__=='__main__':build()
