"""Key-verified complete slate inputs. Every scale uses only the 5006 fit feeds."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from ...cross_source_stack.library import CHOICE, KEYS, WORK as STACK, keyed
from ...exact_covisits.recent.evaluate import arrays
from ...sequential_transducer.context_readout.fit import make_baseline
from ...supervised_item_identity.trajectory_choice.data import load
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, components, digest
from .method import WORK, save


def main():
    WORK.mkdir(exist_ok=True)
    hdir=Path('/tmp/avito-observation-neural-039')
    d,b,fit,prior=make_baseline()
    f,i,y,t,cal=(d[k] for k in ('f','i','y','t','prior'))
    st,n=components(f); off=np.r_[st,len(f)].astype('i4')
    keys,old,recent=arrays('val')
    np.testing.assert_array_equal(keys['feed_id'],f)
    np.testing.assert_array_equal(keys['item_id'],i)
    atlas=load('val')
    for a,v in [('feed',f),('item',i)]: np.testing.assert_array_equal(atlas[a],v)
    meta=pl.read_parquet(hdir/'validation.parquet').with_row_index('row').sort(KEYS)
    for a,v in [('feed_id',f),('item_id',i),('target',y)]:np.testing.assert_array_equal(meta[a],v)
    h=np.load(hdir/'validation.npy',mmap_mode='r')
    index=meta['row'].to_numpy()
    cp=Path('solution/history-neural-fulltrain-r02/seed-666/pretrained.pt')
    manifest=json.loads((hdir/'manifest.json').read_text())
    assert h.shape==(len(y),128) and digest(cp)==manifest['anchor_sha256']
    strongfile=STACK/'strong-val.parquet'; choicefile=CHOICE/'validation-predictions-equal-42-666.parquet'
    strong=keyed(strongfile,keys,['r02_source','catboost_source','hstu_source'])
    choice=keyed(choicefile,keys,['direct','intrinsic'])
    group={'fit':fit[st],'cal':cal[st],'early':(t[st]>FIT_END)&(t[st]<=TUNE_END),'late':t[st]>TUNE_END}
    assert [int(v.sum()) for v in group.values()]==[5006,2524,2069,4811]
    np.testing.assert_array_equal(fit,np.repeat(group['fit'],n))
    np.testing.assert_array_equal(cal,np.repeat(group['cal'],n))
    assert np.stack(list(group.values())).sum(0).max()==1
    names=([f'h{k}' for k in range(128)]+['base','r02','catboost','hstu','choice_direct','choice_intrinsic',
        'covisit_old','covisit_recent']+[f'f{k+1}' for k in range(5)]+[f'pct{k+1}' for k in range(5)])
    extra=np.column_stack([b,strong,choice,old,recent,atlas['x'],atlas['rank']])
    dest=np.lib.format.open_memmap(WORK/'features.npy',mode='w+',dtype='f4',shape=(len(f),len(names)))
    scales=[]
    for lo in range(0,len(names),8):
        hi=min(lo+8,len(names))
        z=(h[index,lo:hi] if lo<128 else extra[:,lo-128:hi-128]).astype('f8')
        assert np.isfinite(z).all()
        z-=np.repeat(np.add.reduceat(z,st,axis=0)/n[:,None],n,axis=0)
        scale=np.sqrt((np.add.reduceat(z*z,st,axis=0)[group['fit']]/n[group['fit'],None]).mean(0))
        scale=np.where(scale>.01,scale,1.)
        dest[:,lo:hi]=np.clip(z/scale,-6,6);scales.extend(scale.tolist())
    dest.flush()
    np.savez(WORK/'data.npz',f=f,i=i,y=y.astype('i1'),b=b.astype('f4'),t=t,off=off,**group)
    save('data.json',dict(groups={k:dict(feeds=int(v.sum()),items=int(n[v].sum()),positives=int(y[np.repeat(v,n)].sum())) for k,v in group.items()},
        rows=len(f),feeds=len(n),protected_source=prior, anchor_sha256=manifest['anchor_sha256'],
        features=names,scales=scales,score_rms=scales[128],input_hashes={str(p):digest(p) for p in [strongfile,choicefile,hdir/'validation.parquet']},
        key_sha256=hashlib.sha256(np.column_stack([f,i]).astype('<i4').tobytes()).hexdigest()))
    print('staged',dest.shape,scales[128],flush=True)


if __name__=='__main__':main()
