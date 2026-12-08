"""Reproduce the legacy source-only fit without gathering its source score or label matrices."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import polars as pl
from ..fdx_pilot.train import training_indices
from ..dec04_exposure import fit
from .run import OLD,OUT
from .aggregate import select_recipe_chunked,prepare,log_targets,iter_logits,write_logits,FORMS

def verify():
    table=pl.read_parquet(fit.FLAT/'train/feeds.parquet')
    allids=training_indices(len(table),630242,20261202)
    ids=np.load(OUT/'calibration-ids.npz')['fit_absolute_fidx']
    loc=np.searchsorted(allids,ids)
    np.testing.assert_array_equal(allids[loc],ids)
    n=table['M'].to_numpy()[allids].astype('i8')
    labels=np.load(fit.FLAT/'train/cand_target.npy',mmap_mode='r')
    original=[np.load(OLD/f'{name}-train.npy',mmap_mode='r') for name in ('baseline','teacher')]
    result=select_recipe_chunked(original,n,labels,loc,label_offsets=table['cand_off'].to_numpy()[allids])
    reference=json.load(open(OUT/'results.json'))['source']['fit_recipe']
    if result['form']!=reference['form'] or abs(result['temperature']-reference['temperature'])>.025 or abs(result['fit_nll']-reference['fit_nll'])>.00015:
        raise ValueError(f'Streaming fit deviates from dense fit: {result}')
    rng=np.random.default_rng(8648)
    sizes=np.array([1,3,7,5,11,2,4,8]);teachers=rng.normal(size=(6,sizes.sum()));teachers[1]=99.
    weights=rng.uniform(size=(6,len(sizes)));weights[1,::2]=0
    block=prepare(teachers,sizes,weights)
    recipes=[{'form':form,'temperature':.9} for form in FORMS]
    for recipe in recipes:
        desired=log_targets(block,**recipe)
        original_probs=np.exp(desired)
        with TemporaryDirectory(dir=OUT) as tmp:
            out=Path(tmp)/'teacher.npy'
            write_logits(out,teachers,sizes,recipe,weights=weights,feed_batch=3)
            logits=np.load(out)
            actual=np.exp(logits);actual/=np.add.reduceat(actual,block[-1])[block[-2]]
            np.testing.assert_allclose(original_probs,actual,atol=2e-7,rtol=5e-6)
            a=np.concatenate([v for _,v in iter_logits(teachers,sizes,recipe,weights=weights,feed_batch=1)])
            np.testing.assert_allclose(a,logits,atol=3e-7)
    result['dense_reference_temperature']=reference['temperature']
    result['dense_minus_streaming_nll']=reference['fit_nll']-result['fit_nll']
    result['checked_six_teacher_unequal_and_zero_weights']=True
    for p in (OUT/'streaming.json',Path(__file__).parent/'streaming.json'):p.write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
if __name__=='__main__':verify()
