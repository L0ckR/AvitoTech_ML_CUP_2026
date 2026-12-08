import argparse
import numpy as np
import torch
from .stage import WORK,HERE,ARMS,write
from .. import data
from ..train import train,export
from ..evaluate import evaluate


def run(arm):
    full=np.load(WORK/'fit.npz')
    narrow=np.load(data.WORK/'fit.npz')
    hold=dict(np.load(data.WORK/'hold.npz'))
    n=len(full['uid']);steps=6*((n+255)//256)
    dest=WORK/arm
    if arm=='strict_repeated':fit=dict(narrow)
    elif arm=='wide_equal':
        ix=np.load(WORK/'wide-equal-rows.npy')
        fit={k:full[k][ix] for k in full.files}
        steps=6*((len(ix)+255)//256)
    else:fit=dict(full)
    receipt=train(fit,hold,dest,steps)
    write(arm+'-training',receipt)
    export(dest)
    write(arm+'-evaluation',evaluate(dest))
    print('complete',arm,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=ARMS)
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    run(p.parse_args().arm)
