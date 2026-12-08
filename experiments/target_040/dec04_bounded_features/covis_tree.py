"""Measure eight reconstructed FDX inputs with equally sized density and uniform source cohorts."""
import json
from types import SimpleNamespace
import lightgbm as lgb
import numpy as np
from avito_ranker.metrics import ndcg_per_feed

from ..dec04_shift import rank
from ..dec04_exposure import fit
from ..dec04_stack import scores
from ..fdx_pilot import verify,blend
from ..dec04_terminal.teacher import normalize
from .covis import OUT,NAMES

DEST=OUT/'shift-tree'
ARMS=('density','uniform')

def train():
    with np.load(rank.OUT/'train/roster.npz') as s:r=dict(s)
    n=np.diff(r['starts'])
    x=np.load(rank.OUT/'train/x.npy',mmap_mode='r')
    info=json.loads((rank.OUT/'train/info.json').read_text())
    with np.load(OUT/'train-roster.npz') as s:ids,off=s['ids'],s['off']
    extra=np.load(OUT/'train.npy',mmap_mode='r')
    with np.load(rank.OUT/'arms.npz') as members:
        for name in ARMS:
            sel=np.isin(r['ids'],members[name])
            if not np.array_equal(r['ids'][sel],members[name]):raise ValueError('Different source training arm')
            ix=np.searchsorted(ids,members[name])
            if not np.array_equal(ids[ix],members[name]) or not np.array_equal(off[ix+1]-off[ix],n[sel]):
                raise ValueError('Source coverage mismatch')
            m=n[sel];read=np.arange(m.sum())+np.repeat(off[ix]-(m.cumsum()-m),m)
            rows=np.repeat(sel,n)
            features=np.column_stack([fit.prepare_x(x,info,rows),np.log1p(extra[read])])
            names={'features':[*info['features'],*NAMES]}
            rank.train_model(name,features,m,r['labels'][rows],r['p'][sel],r['positions'][rows],names,DEST)

def evaluate():
    val,vg,keys=blend.load_split(blend.FLAT,'val',scores.ALIGN['val'])
    lab=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),val,vg,keys)
    masks=blend.wave_masks(val);y=lab['target'].to_numpy();n=val['M'].to_numpy()
    models={k:lgb.Booster(model_file=str(DEST/f'{k}.lgb')) for k in ARMS}
    chosen={};report={}
    for s in ('val','test'):
        x,info,r=fit.matrix(s)
        a=np.column_stack([fit.prepare_x(x,info),np.log1p(np.load(OUT/f'{s}.npy',mmap_mode='r'))])
        for name,model in models.items():
            if s=='val':
                hold=masks['early'];nn=n[hold];er=hold[vg]
                early={k:float(ndcg_per_feed(model.predict(a[er],num_iteration=k,num_threads=2),y[er],nn.cumsum()-nn,nn).mean()) for k in rank.STEPS}
                chosen[name]=max(early,key=early.get)
            p=normalize(model.predict(a,num_iteration=chosen[name],num_threads=2).astype('f4'),np.diff(r['starts']))
            if not np.isfinite(p).all():raise ValueError('Nonfinite predictions')
            np.save(DEST/f'{name}-{s}.npy',p)
            if s=='val':
                waves,signature=scores.official_report(lab,p,val,vg,masks)
                baseline=np.load(rank.OUT/f'{name}-val.npy')
                report[name]=dict(rounds=chosen[name],steps=early,waves=waves,signature=signature,
                                  paired=rank.paired(p,baseline,y,val,masks))
                print(name,waves,report[name]['paired']['all'],flush=True)
            elif name=='density':
                tt,tg,tk=blend.load_split(blend.FLAT,'test',scores.ALIGN['test'])
                report[name]['test']=blend.serialize_submission(DEST/'density-submission.parquet',p,tk,blend.TEMPLATE)
    (DEST/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    train();evaluate()
