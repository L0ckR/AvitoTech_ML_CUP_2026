import json
import numpy as np
import torch

from .run import train,predict,SEEDS
from .data import val,HERE,WORK,ANCHOR,FIT_END,digest,write
from .evaluate import evaluate
from ..r02_tuning.run import FULL,schedule

def main():
    assert torch.cuda.is_available();z=val()
    for seed in SEEDS:
        file=ANCHOR.parent.parent/f'seed-{seed}/pretrained.pt';p=torch.load(file,map_location='cpu',weights_only=True)
        plan=schedule(z['data'],z['final_train'],FULL,seed=seed)
        control=json.loads((HERE/f'train-{seed}-zero.json').read_text())
        for arm in ['real','shuffled']:
            receipt=HERE/f'gain-train-{seed}-{arm}.json';path=WORK/f'gain-pred-{seed}-{arm}.npy'
            if receipt.exists() and path.exists():continue
            model,audit=train(z,p,seed,arm,plan,embedding_lr=.001,prefix='gain-')
            assert audit['order_sha256']==control['order_sha256']
            rc=predict(z,model,z['final_hold'],arm,'cuda')
            assert np.array_equal(np.isfinite(rc),z['tt']>FIT_END)
            np.save(path,rc)
            if arm=='real':np.save(WORK/f'gain-pred-{seed}-real-flags-removed.npy',predict(z,model,z['final_hold'],'zero','cuda'))
            audit.update(seed=seed,arm=arm,embedding_lr=.001,other_lr=.0001,device=torch.cuda.get_device_name(0),production_sha256=digest(file.read_bytes()))
            write(receipt,audit);print('gain',seed,arm,audit,flush=True)
    evaluate(z,'gain-')
