"""Strict earlier chronological snapshot for learning and later donor labels for temporal transfer."""
import json
from pathlib import Path
import subprocess
import numpy as np
from ..analog_witness.stage import WORK as ANALOG,donors
from ..exact_covisits import data as exact
from ..exact_covisits.release.features import OUT,atomic
from ..shared_assortment.stage import DONOR_END
HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-future-witness')

def main():
    WORK.mkdir(exist_ok=True)
    root=OUT['val'];terms=np.load(root/'terms.npy');ro=donors('first')
    import polars as pl
    keys=ro['feed_id'].to_numpy()
    lut=np.full(max(112000000,terms[-1]+1),-1,'i4');lut[terms]=np.arange(len(terms),dtype='i4')
    packed=[]
    for path in exact.FILES:
        d=pl.read_parquet(path,columns=['feed_id',exact.HIST])
        f=d['feed_id'].to_numpy();ix=np.searchsorted(keys,f);keep=keys[ix.clip(max=len(keys)-1)]==f
        h=(d.with_columns(pl.Series('doc',ix.astype('i4'))).filter(pl.Series(keep)).select('doc',exact.HIST).explode(exact.HIST)
           .filter((pl.col(exact.HIST)>0)&(pl.col(exact.HIST)<len(lut))))
        t=lut[h[exact.HIST].to_numpy()];good=t>=0
        packed.append(np.unique((t[good].astype('u8')<<32)|h['doc'].to_numpy()[good].astype('u8')))
    a=np.concatenate(packed);a.sort();cnt=np.bincount((a>>32).astype('i4'),minlength=len(terms))
    p=np.load(root/'indptr.npy',mmap_mode='r');docs=np.load(root/'docs.npy',mmap_mode='r');ts=np.load(root/'doc_ts.npy',mmap_mode='r')
    older=ts<DONOR_END-8*86400
    good=older[docs];cs=np.r_[0,good.cumsum(dtype='i8')]
    summary={}
    for k,off,dd,nd in [('first',np.r_[0,cnt.cumsum(dtype='i8')],a.astype('i4'),len(ro)),('old-first',cs[p],docs[good],len(ts))]:
        dest=WORK/k;dest.mkdir(exist_ok=True)
        for slug in ['query_item','history','query_off','hist_off','excluded_doc']:
            link=dest/(slug+'.npy')
            if not link.exists():link.symlink_to(root/(slug+'.npy'))
        assert np.max(np.load(root/'excluded_doc.npy'))<0
        atomic(dest/'indptr.npy',off);atomic(dest/'docs.npy',dd)
        subprocess.run([str(root/'search-exact'),str(dest),str(nd)],check=True)
        score=np.fromfile(dest/'flags.bin',dtype='u1').reshape(-1,2);assert np.array_equal(score[:,0],score[:,1])
        summary[k]=dict(last=int(ro['timestamp'].max()) if k=='first' else int(ts[older].max()),donors=len(ro) if k=='first' else int(older.sum()),edges=len(dd),witnesses=int(score[:,0].sum()))
        if k=='first':
            store=ANALOG/'first-val';store.mkdir(exist_ok=True)
            off.astype('i4').tofile(store/'indptr.bin');dd.astype('i4').tofile(store/'docs.bin')
    (HERE/'historical.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)
if __name__=='__main__':main()
