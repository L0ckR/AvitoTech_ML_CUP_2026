"""Check geometry and symmetry of the held-out choice and shuffle controls."""
import numpy as np
import torch

from .model import (ARMS,HERE,WORK,INTERVENTIONS,LATE,MAIN_SHUFFLE,Trajectory,load,
                    nuisance_design,performance,permutations,pred,record)


def contrast(s):
    a=s.astype('f8').reshape(-1,4)
    return a[:,0]-a[:,1]+a[:,2]-a[:,3]


def audit():
    models={}
    for a in ARMS:
        ck=torch.load(WORK/f'trajectory-{a}.pt',weights_only=True,map_location='cpu')
        mdl=Trajectory(a=='bag');mdl.load_state_dict(ck['model'])
        models[a]=mdl.cuda().eval()
    reports={};shuffle_report={}
    for name in LATE:
        z=load(name);p=z['pos'].reshape(-1,4).astype('i4')
        a=p[:,0]-p[:,1];b=p[:,3]-p[:,2]
        same=a*b>0;near=np.maximum(np.abs(a),np.abs(b))<=10
        if name.endswith('near'):assert (same&near).all()
        if name=='late-diff':assert same.all()
        vals=pred(models,z);score={k:contrast(v) for k,v in vals.items()}
        off=nuisance_design(z)@ck['offset']
        modelscores={'offset':off,**{k:off+v for k,v in score.items()},
                     'order_only':score['real']-score['real_order_sham4'],
                     'control_order_only':score['sham_real_order']-score['sham_order_sham4']}
        reports[name]={tag:{k:performance(v[index]) for k,v in modelscores.items()} for tag,index in
                       [('all',np.ones(len(a),bool)),('same_screen_order',same),
                        ('same_screen_order_both_distance_at_most_10',same&near)] if index.any()}
        feeds=z['feed_key'][:2500];hlen=z['hlen'][:len(feeds)]
        support=np.arange(128)[None,:]<hlen[:,None]
        p0=permutations(feeds,hlen,MAIN_SHUFFLE)
        for salt in [MAIN_SHUFFLE,*INTERVENTIONS]:
            p1=permutations(feeds,hlen,salt)
            np.testing.assert_array_equal(np.sort(p1,axis=1),np.broadcast_to(np.arange(128),p1.shape))
            assert np.all((p1<hlen[:,None])==support) and np.all(p1[~support]==np.broadcast_to(np.arange(128),p1.shape)[~support])
            if salt!=MAIN_SHUFFLE and (hlen>=24).any():assert (p0[hlen>=24]!=p1[hlen>=24]).any(axis=1).all()
        shuffle_report[name]=dict(feeds_tested=len(feeds),salts_tested=5,
            fraction_valid_slots_changed=float(np.mean((p0!=np.arange(128)[None,:])[support])))
    record(HERE/'source_geometry.json',dict(scores=reports,shuffle_checks=shuffle_report))


if __name__=='__main__':
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=True
    audit()
