"""Repeat the frozen positive-pair pipeline with the weaker 16-token anchor only."""
import argparse
import json
from pathlib import Path
import numpy as np
from .. import data,train,evaluate,ceiling

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-observability-subtypes-anchor16')
SOURCE=data.SOURCE/'anchor16'


def write(name,payload):
    (HERE/(name+'.json')).write_text(json.dumps(payload,indent=2)+'\n')


def transfer():
    out={}
    for fitted in [data.WORK,WORK]:
        for probed in [data.WORK,WORK]:
            d=dict(np.load(probed/'hold.npz'))
            name=f'{"strict" if fitted==data.WORK else "anchor16"}_to_{"strict" if probed==data.WORK else "anchor16"}'
            out[name]={}
            for arm in train.ARMS:
                m=dict(np.load(fitted/f'{arm}.npz'))
                score=train.linear_features(d['X'],d['category'],m['mean'],m['sd'],arm=='item')@m['w']
                out[name][arm]=train.measure(score,d)
    write('cross_check',out)


if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('step',choices=['data','train','evaluate','ceiling','cross'])
    step=arg.parse_args().step
    if step=='data':data.main(SOURCE,WORK,write)
    elif step=='train':train.main(WORK,write)
    elif step=='evaluate':evaluate.main(WORK,write)
    elif step=='ceiling':ceiling.main(SOURCE,WORK,write)
    else:transfer()
