"""Replace the back of the frozen personal choice expert's memory on matched returning feeds."""
import json
import numpy as np
import polars as pl
import torch
from .stage import HERE, WORK
from .memory import ARMS
from ..choice_expert.run import WORK as CHOICE, Data, ChoiceExpert
from ..market.graph import RAW_TRAIN, RAW_VAL, embeddings


def tensor(x):
    return torch.from_numpy(x).long()


def main():
    torch.set_num_threads(3)
    data=Data(CHOICE/'val.npz',RAW_VAL,'cpu')
    d=data.d
    with np.load(WORK/'memory-val.npz') as archive:
        memory={k:archive[k] for k in ['feed','item','n','slots',*ARMS]}
    np.testing.assert_array_equal(memory['feed'],d['feed'])
    np.testing.assert_array_equal(memory['item'],d['item'])
    n=memory['n'];offset=d['offset'];st=memory['slots']
    selected=np.flatnonzero(st>0)
    selected=selected[np.argsort(n[selected],kind='stable')]
    changed=np.zeros((len(d['item']),len(ARMS)),np.float32)
    tables={'archive':embeddings(RAW_TRAIN),'foreign':embeddings(RAW_TRAIN),'current':embeddings(RAW_VAL)}
    # Cache a small table of new vectors once on CPU. Missing back slots stay at their usual embeddings.
    new={}
    for arm in ARMS:
        meta=memory[arm];idx=meta[:,:,3]
        valid=idx>=0
        newvec=np.zeros((*idx.shape,128),np.int8)
        newvec[valid]=tables[arm][idx[valid]]
        new[arm]=newvec
    checks={}
    with torch.inference_mode():
        for seed in [42,666]:
            model=ChoiceExpert()
            model.load_state_dict(torch.load(CHOICE/f'expert-{seed}.pt',map_location='cpu',weights_only=True))
            model.eval()
            ref_path=CHOICE/('validation-predictions.parquet' if seed==42 else 'validation-predictions-666.parquet')
            ref=pl.read_parquet(ref_path)
            np.testing.assert_array_equal(ref['item_id'].to_numpy(),d['item'])
            np.testing.assert_array_equal(ref['feed_id'].to_numpy(),np.repeat(d['feed'],n))
            original=(ref['direct']-ref['intrinsic']).to_numpy()
            errors=[]
            for start in range(0,len(selected),24):
                b=selected[start:start+24]
                col=np.arange(n[b].max())
                valid=col[None,:]<n[b,None]
                row=np.where(valid,offset[b,None]+col,0)
                cand,latent=data.item(model,row)
                categories=data.get('cat',row).long()
                base=model.personal(data.profile(model,b),cand,latent,categories)
                errors.append(base.numpy()[valid]-original[row[valid]])
                swap=np.arange(16)[None,:]<st[b,None]
                swap=torch.from_numpy(swap)
                for j,arm in enumerate(ARMS):
                    h=data.embed[data.get('hist_idx',b).long()].clone()
                    h[:,16:]=torch.where(swap[:,:,None],torch.from_numpy(new[arm][b]),h[:,16:])
                    meta=memory[arm][b]
                    hist=[]
                    for i,key in enumerate(['hcat','htype','hsource']):
                        old=data.get(key,b).long().clone()
                        old[:,16:]=torch.where(swap,tensor(meta[:,:,i]),old[:,16:])
                        hist.append(old)
                    buyer=model.buyer(data.get('user',b),h,*(x.clamp_min(0) for x in hist),hist[0]>=0)
                    score=model.personal(buyer,cand,latent,categories)
                    changed[row[valid],j]+=(score-base).numpy()[valid]*.5
            error=np.concatenate(errors)
            mae=float(np.abs(error).mean());max_diff=float(np.abs(error).max())
            assert max_diff<.025 and mae<.002, (seed,max_diff,mae)
            checks[seed]={'cpu_minus_cached_gpu_max':max_diff,'cpu_minus_cached_gpu_mae':mae,'rows':len(error)}
            print('scored seed',seed,checks[seed],flush=True)
    np.save(WORK/'personal_changes.npy',changed)
    (HERE/'parity.json').write_text(json.dumps(checks,indent=2)+'\n')


if __name__=='__main__':
    main()
