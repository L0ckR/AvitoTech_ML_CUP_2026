"""Fixed, equal-weight averaging of the archived buyer-fold checkpoints, per seed."""
import json
import os
from pathlib import Path

import numpy as np
import torch
import polars as pl

from experiments.target_039.position_permutation.refit import train as native
from experiments.target_039.retrieval.measure import OOF, R02
from experiments.target_039.large_signal_search.production_budget_audit.forward.replay import digest

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-buyer-bagging-archive')
SEEDS=(42,666,2026)
KEYS=['feed_id','item_id']


def write(path,doc):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(doc,indent=2)+'\n')
    os.replace(tmp,path)


def load_models(seed,device):
    full=native.load_state(seed)
    paths={f'fold{j}':OOF/f'oof-nn-seed-{seed}-fold-{j}.pt' for j in range(3)}
    folds=[torch.load(path,weights_only=True,map_location='cpu') for path in paths.values()]
    for f in folds:
        assert f['model_params']==full['model_params'] and f['feature_names']==full['feature_names']
        assert f['normalization']==full['normalization'] and f['epoch']==full['epoch']
    mean={}
    summaries={j:[0.,0.] for j in range(3)}
    for name,v in full['state_dict'].items():
        mats=[f['state_dict'][name] for f in folds]
        if v.is_floating_point():
            stacked=torch.stack(mats).double()
            mean[name]=stacked.mean(0).to(v.dtype)
            for j in summaries:
                summaries[j][0]+=torch.sum((stacked[j]-mean[name].double())**2).item()
                summaries[j][1]+=v.numel()
        else:
            assert all(torch.equal(x,v) for x in mats)
            mean[name]=v
    names=['full','fold0','fold1','fold2','soup']
    states=[full,*folds,{**full,'state_dict':mean}]
    models={k:native.model_from(s,device).eval() for k,s in zip(names,states)}
    p=native.TEACHER/f'seed-{seed}'/'pretrained.pt'
    receipt={'seed':seed,'epoch':full['epoch'],'normalization':full['normalization'],
             'input_names':full['feature_names'],'model_params':full['model_params'],
             'pretrain':{'file':str(p),'sha256':digest(p)},
             'checkpoints':{k:{'file':str(p),'sha256':digest(p)} for k,p in {**paths,'full':native.TEACHER/f'seed-{seed}'/'model.pt'}.items()},
             'member_weight_rms_to_soup':{str(j):np.sqrt(a/b) for j,(a,b) in summaries.items()}}
    return models,receipt


@torch.inference_mode()
def main():
    WORK.mkdir(exist_ok=True)
    native.set_libraries('cuda')
    assert torch.cuda.is_available() and digest(native.PRIOR)==native.PRIOR_SUM
    device=torch.device('cuda')
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    full=native.load_state(42)
    data,held=native.prepare_validation(full)
    data.set_normalization(full['normalization'])
    widths=np.diff(data.offsets);history=np.diff(data.history_offsets)
    held=held[np.lexsort((history[held],widths[held]//32,history[held]//32))]
    row_lists=[np.arange(data.offsets[j],data.offsets[j+1],dtype='i4') for j in held]
    flat=np.concatenate(row_lists)
    input_keys=data.keys[flat].select(KEYS)
    order=input_keys.with_row_index('_row').sort(KEYS)['_row'].to_numpy()
    keys=input_keys[order]
    keys.write_parquet(WORK/'keys.parquet')
    assert len(flat)==662210 and not keys.is_duplicated().any()
    allmodels={};receipt={}
    for seed in SEEDS:
        ms,meta=load_models(seed,device)
        assert meta['normalization']==full['normalization']
        allmodels.update({f'{seed}-{key}':m for key,m in ms.items()})
        receipt[str(seed)]=meta
        stored=pl.read_parquet(R02/f'seed-{seed}'/'validation_predictions.parquet').sort(KEYS)
        assert keys.equals(stored.select(KEYS).cast(keys.schema))
        np.testing.assert_array_equal(data.targets.numpy()[flat[order]],stored['target'].to_numpy())
    pred={k:np.empty(len(flat),'f4') for k in allmodels}
    period=np.r_[0,np.cumsum(widths[held])]
    for start in range(0,len(held),24):
        ids=held[start:start+24]
        batch=native.device_batch([data[int(k)] for k in ids],device)
        batch.pop('target')
        mask=~batch['candidate_padding']
        sl=slice(period[start],period[start+len(ids)])
        for tag,model in allmodels.items():
            pred[tag][sl]=model(batch)[mask].cpu().numpy()
        if start%1200==0:print('feeds completed',start+len(ids),flush=True)
    for tag,v in pred.items():
        v=v[order]
        assert np.isfinite(v).all()
        np.save(WORK/(tag+'.npy'),v)
    write(HERE/'lineage.json',dict(torch=torch.__version__,device=torch.cuda.get_device_name(),
         batch=24,score_precision='FP32 TF32 disabled',held_rows=len(flat),held_feeds=len(held),
         key_sha256=digest(WORK/'keys.parquet'),prior_sha256=native.PRIOR_SUM,seeds=receipt,
         forward_sha256={tag:digest(WORK/(tag+'.npy')) for tag in pred},
         protocol_sha256=digest(HERE/'protocol.md'),fold_sha256=digest(OOF/'folds.parquet')))
    print('complete',flush=True)


if __name__=='__main__':main()
