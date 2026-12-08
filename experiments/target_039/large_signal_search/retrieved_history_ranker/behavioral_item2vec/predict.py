"""Predict a matched pair of cold-safe, category- and frequency-centered CBOW residuals."""
import json
import numpy as np
import polars as pl
from . import data as ds
from ..id_residual_pilot import run as source


def lookup(ids, raw):
    j=np.searchsorted(ids,raw)
    keep=(j<len(ids))&(ids[np.minimum(len(ids)-1,j)]==raw)
    return np.where(keep,j+1,0).astype('i4')


def query_ids(indices):
    selected=[]
    for q in indices:
        if q>0 and q not in selected:
            selected.append(int(q))
            if len(selected)==5:break
    return selected


def main():
    meta=source.read(ds.HERE/'fit.json')
    for name,stamp in meta['output_files'].items():
        if source.digest(ds.WORK/(name+'.npy'))!=stamp:raise ValueError(name)
    assert meta['protocol_sha256']==source.digest(ds.HERE/'protocol.md')
    with np.load(ds.WORK/'vocab.npz') as v:
        ids=v['ids'];freq=np.r_[np.uint32(0),v['counts']]
    inp,out,sham,topic=[np.load(ds.WORK/(k+'.npy'),mmap_mode='r') for k in ('input','output','sham','topic')]
    grouped=np.zeros(len(freq),dtype='i4')
    ok=sham>0
    grouped[ok]=topic[ok]*32+np.floor(np.log2(freq[ok])).astype('i4')
    assert np.array_equal(grouped[ok],grouped[sham[ok]]) and not np.any(sham[ok]==np.flatnonzero(ok))
    n=np.bincount(grouped[ok])
    centers=np.empty((len(n),ds.DIM),'f4')
    for j in range(ds.DIM):
        sums=np.bincount(grouped[ok],weights=out[ok,j],minlength=len(n))
        centers[:,j]=sums/np.maximum(1,n)
    frames=[]
    changed_self=0
    for k in range(64):
        feed,sizes,hid,hlen,iid=[source.arr('val',k,n) for n in ('feed','size','hid','hlen','iid')]
        hist=lookup(ids,hid[:,:16])
        q=lookup(ids,iid)
        active=ok[q]
        values=np.zeros((2,len(iid)),'f4')
        off=np.r_[0,sizes.cumsum()]
        for r,(lo,hi) in enumerate(zip(off[:-1],off[1:])):
            prior=query_ids(hist[r,:min(16,hlen[r])])
            if not prior:
                active[lo:hi]=False
                continue
            slots=lo+np.flatnonzero(active[lo:hi])
            if not len(slots):continue
            self_in_context=np.isin(q[slots],prior[:4])
            changed_self+=int(self_in_context.sum())
            sets=[(slots[~self_in_context],prior[:4])]
            for key in np.unique(q[slots[self_in_context]]):
                sets.append((slots[q[slots]==key],[v for v in prior if v!=key][:4]))
            for selected,ctx in sets:
                if not len(ctx):
                    active[selected]=False
                    continue
                if not len(selected):continue
                weights=np.array([8,4,2,1][:len(ctx)],dtype='f4')
                h=(weights/weights.sum())@inp[ctx]
                targets=q[selected]
                mean=centers[grouped[targets]]
                for a,v in enumerate((targets,sham[targets])):
                    values[a,selected]=((out[v]-mean)@h).clip(-3.,3.)
        if not np.isfinite(values).all() or np.any(values[:,~active]!=0):
            raise ValueError('Cold fallback or finite check failed')
        frames.append(pl.DataFrame(dict(feed_id=np.repeat(feed,sizes),item_id=iid,
                                       supported=active,real=values[0],sham=values[1])))
    frame=pl.concat(frames).sort('feed_id','item_id')
    assert len(frame)==1389971 and not frame.select('feed_id','item_id').is_duplicated().any()
    path=ds.WORK/'val.parquet';frame.write_parquet(path)
    source.atomic_json(ds.HERE/'predictions.json',dict(rows=len(frame),supported=int(frame['supported'].sum()),
        own_id_removed_rows=changed_self,sha256=source.digest(path),trained_sha256=source.digest(ds.HERE/'fit.json'),
        protocol_sha256=source.digest(ds.HERE/'protocol.md'),path=str(path)))


if __name__=='__main__':
    main()
