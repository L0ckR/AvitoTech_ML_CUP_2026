"""Transfer the gradient selector to identical E125 models with bounded co-visit inputs."""
import gc
import hashlib
import json
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from ..dec04_ensemble.mixer import HOST
from ..dec04_neural import density
from ..dec04_neural.archive_model import ArchiveRanker
from ..dec04_neural.content import RAW
from ..dec04_neural.train import SEED, evaluation_split, score
from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array

OUT=HOST/'dec05_gradient/e125'
ARMS=('uniform','density','align-full','align-fold0','align-fold1')


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    if (OUT/'fit.json').exists():
        return
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    with np.load(HOST/'dec05_gradient/native-inputs.npz') as data:
        arms={name:data['train_absolute_'+name] for name in ARMS}
        select=data['val_selector']
    table,eligible,_=temporal_split()
    np.testing.assert_array_equal(np.flatnonzero(select>=0),eligible)
    assert set(np.unique(select))=={-1,0,1}
    ids=np.unique(np.concatenate(list(arms.values())))
    meta=read_feeds('train')
    test_users=read_feeds('test')['user_id'].to_numpy()
    forbidden=np.r_[test_users,table['user_id'].to_numpy()]
    assert not np.isin(meta['user_id'].to_numpy()[ids],forbidden[forbidden>0]).any()
    with np.load(HOST/'dec04_shift/density.npz') as p:
        ix=np.searchsorted(p['ids'],ids)
        np.testing.assert_array_equal(p['ids'][ix],ids)
        prob=torch.as_tensor(p['prandom'][ix],device='cuda')
    source=density.OUT.parent/'e125-checkpoints/selected.pt'
    with source.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    train=compact_subset(meta,ids,RAW,torch.device('cuda'),256,scattered=True)
    density.insert_covis('train',ids,train)
    for name,panel in arms.items():
        path=OUT/f'{name}.pt'
        if path.exists():
            continue
        assert np.array_equal(np.unique(panel),panel) and len(panel)==density.N
        slots=np.searchsorted(ids,panel)
        np.testing.assert_array_equal(ids[slots],panel)
        torch.manual_seed(SEED)
        model=ArchiveRanker().cuda()
        model.load_state_dict(torch.load(source,weights_only=True))
        density.attach_adapter(model)
        print('fit',name,flush=True)
        density.fine_tune(model,train,slots,prob)
        torch.save(model.state_dict(),OUT/'state.tmp')
        (OUT/'state.tmp').replace(path)
        del model
    del train
    gc.collect()
    torch.cuda.empty_cache()
    for split in ('val','test'):
        data=evaluation_split(split,256)
        density.insert_covis(split,np.arange(data.n_feeds),data)
        for name in ARMS:
            file=OUT/f'{name}-{split}.npy'
            if file.exists() or (split=='test' and 'fold' in name):
                continue
            model=ArchiveRanker().cuda()
            density.attach_adapter(model)
            model.load_state_dict(torch.load(OUT/f'{name}.pt',map_location='cpu',weights_only=True))
            v=score(model,data)
            if v.shape!=(int(data.feed_sizes.sum()),) or not np.isfinite(v).all():
                raise ValueError(f'Incomplete {name} on {split}')
            write_array(file,v)
            print(split,name,flush=True)
            del model
        if split=='val':
            out=np.load(OUT/'align-full-val.npy')
            mask=np.repeat(select,data.feed_sizes)
            for k in (0,1):
                r=mask==k
                out[r]=np.load(OUT/f'align-fold{k}-val.npy',mmap_mode='r')[r]
            write_array(OUT/'align-val.npy',out)
        del data
    fit=dict(initial_sha256=digest,seed=SEED,train_feeds_per_arm=density.N,steps=density.N//density.BATCH,
             train_fidx_sha256={k:hashlib.sha256(v.astype('<i8').tobytes()).hexdigest() for k,v in arms.items()},
             validation_selector_counts={int(k):int((select==k).sum()) for k in np.unique(select)},
             validation_rows_used_to_select_source='first 7492 eligible slates, exclusions by buyer, two folds in aggregate val')
    (OUT/'fit.tmp').write_text(json.dumps(fit,indent=2)+'\n')
    (OUT/'fit.tmp').replace(OUT/'fit.json')


if __name__=='__main__':
    main()
