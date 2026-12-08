"""Compare weight averaging to output averaging on a single bounded FDX training trajectory."""
import argparse
import json

import numpy as np
import torch
from avito_ranker.data.loader import load_split
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from avito_ranker.training.predict import predict

from .. import validation
from ..dec04_bounded_features.covis_inputs import attach
from ..dec04_ensemble.mixer import HOST, layout
from ..dec04_native.train import CAP, HISTORY, MAX_FEEDS
from ..fdx_pilot.train import write_array

ARMS = {'average_234': (2,3,4), 'average_2345': (2,3,4,5), 'logits_2345': (2,3,4,5)}


def main(cohort):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    SRC=HOST/'dec04_native/panel-density160/covis'/('exam-adapted' if cohort=='density' else 'exam-uniform')
    OUT=HOST/'dec05_checkpoints'
    if cohort=='uniform':OUT=OUT/'uniform'
    OUT.mkdir(exist_ok=True, parents=True)
    source=torch.load(SRC/'source.pt',map_location='cpu',weights_only=True)
    cfg=RankerConfig.from_dict(source['config'])
    bare=InputView(tuple(c for c in cfg.view.columns if c.file.startswith('ctx_')))
    model=Ranker(cfg).cuda().eval()
    states={k:torch.load(SRC/f'epoch-{k}.pt',map_location='cpu',weights_only=True) for k in (2,3,4,5)}
    for arm,epochs in ARMS.items():
        if arm.startswith('average'):
            states[arm]={name:torch.stack([states[e][name] for e in epochs]).mean(0)
                         if src.is_floating_point() else src for name,src in states[epochs[0]].items()}
    table,off,n,g=layout('val')
    t,users=table['timestamp'].to_numpy(),table['user_id'].to_numpy()
    early=(t>validation.FIT_END)&(t<=validation.TUNE_END)
    test_users=layout('test')[0]['user_id'].to_numpy()
    banned=np.union1d(users[(t>validation.TUNE_END)&(users>0)],test_users[test_users>0])
    early &= ~np.isin(users,banned)
    ids=np.flatnonzero(early)
    rows=early[g]
    ns=n[early]
    def dataset(split):
        data=load_split(split,bare,'cuda',HISTORY)
        attach(split,data,bare)
        if data.view!=cfg.view:raise ValueError('Checkpoint input order changed')
        return data
    data=dataset('val')
    curve={}
    def measure(v):
        return float(ndcg_per_feed(v,data.targets[rows],ns.cumsum()-ns,ns).mean())
    def infer(key,data,subset):
        model.load_state_dict(states[key])
        return predict(model,data,subset,max_candidates=CAP,max_feeds=MAX_FEEDS,tf32=True)
    for tag in ('early','swa'):
        curve[tag]=measure(np.load(SRC/f'{tag}-val.npy')[rows])
    for arm,epochs in ARMS.items():
        if arm.startswith('average'):
            v=infer(arm,data,ids)[rows]
        else:
            v=np.mean([infer(k,data,ids)[rows] for k in epochs],axis=0)
        curve[arm]=measure(v)
    chosen=max(curve,key=curve.get)
    teacher=max((a for a in curve if a!='logits_2345'),key=curve.get)
    print('early',len(ids),curve,chosen,flush=True)
    for split in ('val','test'):
        if split=='test':
            data=dataset(split)
        if chosen in ('early','swa'):
            pred=np.load(SRC/f'{chosen}-{split}.npy')
        elif chosen.startswith('average'):
            pred=infer(chosen,data,None)
        else:
            pred=np.mean([infer(k,data,None) for k in ARMS[chosen]],axis=0)
        if pred.shape!=(data.n_candidates,) or not np.isfinite(pred).all():
            raise ValueError(f'Bad candidate scores on {split}')
        write_array(OUT/f'selected-{split}.npy',pred.astype('f4',copy=False))
        if teacher.startswith('average'):
            teacher_pred=pred if teacher==chosen else infer(teacher,data,None)
            write_array(SRC/f'{teacher}-{split}.npy',teacher_pred)
        del data
    if teacher.startswith('average'):
        pending=SRC/f'{teacher}.pending'
        torch.save(dict(model=states[teacher],config=source['config'],record=source['record']),pending)
        pending.replace(SRC/f'{teacher}.pt')
    receipt=SRC/'teacher-choice.pending'
    receipt.write_text(json.dumps(dict(checkpoint=teacher,early=curve,early_slates=len(ids)),indent=2)+'\n')
    receipt.replace(SRC/'teacher-choice.json')
    (OUT/'fit.json').write_text(json.dumps(dict(early=curve,selected=chosen,early_slates=len(ids),
        source=str(SRC),train_slates=160000),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',nargs='?',choices=('density','uniform'),default='density')
    main(parser.parse_args().cohort)
