"""Repeat the fixed paired-score experiment for strict and relaxed original-zero sources."""
import argparse
import numpy as np
import torch
from .data import WORK,TAGS,write
from ...subtypes import train,evaluate
from ....input_information.sequence_negatives.choice_pilot.train import Model,predict


def score(work,arm,x,c):
    if (work/f'{arm}.pt').is_file():
        s=torch.load(work/f'{arm}.pt',map_location='cpu',weights_only=True)
        m=Model();m.load_state_dict(s['state']);m.eval()
        return predict(m,x,c,arm=='item',np.array(s['mean'],'f4'),np.array(s['sd'],'f4'))
    v=np.load(work/f'{arm}.npz')
    return train.linear_features(x,c,v['mean'],v['sd'],arm=='item')@v['w']


def diagnostic():
    info={}
    for train_tag in TAGS:
        for eval_tag in TAGS:
            held=dict(np.load(WORK/eval_tag/'hold.npz'))
            n=len(held['uid']);scopes={'all':np.ones(n,bool),'before_last':held['before_last'],
                 'after_last':~held['before_last'],'within_day':held['new_t']-held['old_t']<=86400,
                 'before_last_and_day':held['before_last']&(held['new_t']-held['old_t']<=86400),
                 'visible_shown_higher':held['positions'][:,0]<held['positions'][:,1],
                 'visible_shown_lower':held['positions'][:,0]>held['positions'][:,1],
                 'soft_alignment_only':held['soft_only']}
            entry={}
            for arm in train.ARMS:
                pred=score(WORK/train_tag,arm,held['X'],held['category'])
                if train_tag==eval_tag:
                    np.testing.assert_allclose(pred,np.load(WORK/train_tag/f'hold-{arm}.npy'),atol=1.e-6)
                diff=pred[:,0].astype('f8')-pred[:,1]
                entry[arm]={name:{'pairs':int(idx.sum()),'accuracy':float(((diff[idx]>0)+.5*(diff[idx]==0)).mean()),
                                'nll':float(np.logaddexp(0,-diff[idx]).mean())} for name,idx in scopes.items() if idx.any()}
            info[train_tag+'_to_'+eval_tag]=entry
    write('source-sensitivity',info)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['train','evaluate','diagnostic'])
    p.add_argument('--tag',choices=TAGS,default='strict');args=p.parse_args()
    def store(k,v):write(args.tag+'-'+k,v)
    if args.step=='train':train.main(WORK/args.tag,store)
    elif args.step=='evaluate':evaluate.main(WORK/args.tag,store)
    else:
        torch.set_num_threads(2);diagnostic()
