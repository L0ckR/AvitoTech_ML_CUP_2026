"""Separate interventions on the three archived item-prior inputs."""
import argparse
import json
import numpy as np
from .score import HERE, WORK, inputs, load, map_to_archive, assess, compare, official_scorer
from ..stage import npy

FIELDS=('views_only','engagement_only','history_only')


def stage():
    folder=WORK/'val'
    old=np.load(folder/'old8.npy',mmap_mode='r')
    new=np.load(folder/'real512.npy',mmap_mode='r')
    assert old.shape==new.shape and old.shape[1]==len(FIELDS)
    for c,name in enumerate(FIELDS):
        joint=old.copy()
        joint[:,c]=new[:,c]
        assert joint.dtype==np.float32 and np.isfinite(joint).all()
        npy(folder/(name+'.npy'),joint)


def evaluate():
    f,i,y,b,archive,masks=inputs()
    original=load('native',len(f))
    directions={}
    for name in (*FIELDS,'real512'):
        new=load(name,len(f))
        trial=(archive.astype('f8')+(new.astype('f8')-original)).astype('f4')
        directions[name]=map_to_archive(trial,archive,f,i).astype('f8')-archive
    chosen={}
    results={}
    judge=official_scorer()
    for phase,mask in masks.items():
        values={}
        ff,ii,yy,base=[a[mask] for a in (f,i,y,b)]
        ref=assess(base,ff,ii,yy,judge)
        for name,change in directions.items():
            score=(base.astype('f8')+change[mask]/3.).astype('f4')
            v=assess(score,ff,ii,yy,judge)
            values[name]=compare(v,ref,yy)
        if phase=='cal':
            # Attribution at the same predeclared single-seed weight.
            best=max(FIELDS,key=lambda k:values[k]['delta'])
            chosen['field']=best if values[best]['delta']>0 else 'native'
        values['early_selected_field']=values[chosen['field']] if chosen['field']!='native' else compare(ref,ref,yy)
        results[phase]=values
    (HERE/'fields.json').write_text(json.dumps(dict(selection=chosen,waves=results),indent=2)+'\n')
    print(chosen,{k:{a:round(v['delta'],7) for a,v in r.items()} for k,r in results.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['stage','evaluate'])
    stage() if parser.parse_args().command=='stage' else evaluate()
