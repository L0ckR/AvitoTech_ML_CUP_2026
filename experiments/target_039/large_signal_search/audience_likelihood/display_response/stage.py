"""Select actual candidate impressions and independently witnessed nonresponses."""
import json
from pathlib import Path

import numpy as np
import polars as pl
from ..stage import BANK, WORK as CONTEXT, QUERY, CUT, onefile, raw_dir

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-display-response')
TRAJ=Path('/tmp/avito-supervised-item-identity/trajectory-choice')
TAGS=('late-same','late-diff','late-same-near','late-diff-near')
RECORD=np.dtype([('term','<i4'),('doc','<i4'),('pos','<i2'),('size','<i2'),('cat','u1'),('y','u1'),('pad','u1',(2,))])


def main():
    WORK.mkdir(exist_ok=True)
    frame=pl.read_parquet(QUERY/'witness.parquet',columns=['item_id'])
    source_terms=np.unique(np.concatenate([onefile(TRAJ/k,'roster')[:,:2].ravel() for k in TAGS]))
    terms=np.union1d(frame['item_id'],source_terms).astype('i4')
    assert terms[0]>0
    np.save(WORK/'terms.npy',terms);np.save(WORK/'source-terms.npy',np.searchsorted(terms,source_terms).astype('i4'))
    index=np.zeros(max(112000000,int(terms[-1]+1)),'i4');index[terms]=np.arange(1,len(terms)+1)
    dm=onefile(CONTEXT,'docmap');n=len(terms)
    profiles={k:(np.zeros(n,'i4'),np.zeros((n,5),'f8'),np.full(n,127,'i2'),np.full(n,-1,'i2'))
              for k in ('full','early')}
    dates=onefile(BANK,'source-timestamp')
    nc=np.zeros(2,'i8')
    with (WORK/'events.bin').open('wb') as fp:
        for p in raw_dir('train'):
            feeds=onefile(p,'feed'); good=feeds<len(dm); doc=np.full(len(feeds),-1,'i4');doc[good]=dm[feeds[good]]
            sz=onefile(p,'size');off=onefile(p,'offset')[:-1];pos=onefile(p,'pos');y=onefile(p,'target')
            end=np.maximum.reduceat(pos,off)
            last=np.repeat(end,sz)
            admissible=(pos>0)&(pos<last)&((last>=30)|(pos!=last-2))
            deep=np.maximum.reduceat(np.where(admissible&(y>0),pos,-1),off)
            d=np.repeat(doc,sz);q=index[onefile(p,'iid')]-1
            active=(d>=0)&(q>=0)
            idx=np.flatnonzero(active)
            fq=q[idx];cc=onefile(p,'cat')
            for which,(shown,field,cat_min,cat_max) in profiles.items():
                take=idx if which=='full' else idx[dates[d[idx]]<CUT]
                fe=q[take]
                np.add.at(shown,fe,1)
                np.minimum.at(cat_min,fe,cc[take]);np.maximum.at(cat_max,fe,cc[take])
                np.add.at(field,fe,onefile(p,'x')[take])
            rid=np.flatnonzero(active&admissible&((y>0)|(pos<np.repeat(deep,sz))))
            arr=np.zeros(len(rid),RECORD)
            arr['term']=q[rid];arr['doc']=d[rid];arr['pos']=pos[rid];arr['size']=np.repeat(sz,sz)[rid]
            arr['cat']=cc[rid];arr['y']=y[rid]
            nc+=np.bincount(arr['y'],minlength=2);arr.tofile(fp)
    for which,(shown,field,cat_min,cat_max) in profiles.items():
        cat=np.where(cat_min==cat_max,cat_min,-1)
        np.savez(WORK/f'profiles-{which}.npz',shown=shown,cat=cat,fields=(field/np.maximum(shown[:,None],1)).astype('f4'))
    result=dict(source_docs=len(onefile(BANK,'source-feed')),shown_observations_for_terms=int(profiles['full'][0].sum()),
                eligible_positive=int(nc[1]),
                eligible_observed_deeper_negative=int(nc[0]),exact_ids_queried=n,source_heldout_ids=len(source_terms))
    (HERE/'stage.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
