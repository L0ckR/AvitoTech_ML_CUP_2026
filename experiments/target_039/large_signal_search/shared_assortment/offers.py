"""Estimate exposure by preceding source views, then pack retrieved displays."""
import argparse
import json
import lightgbm as lgb
import numpy as np
import polars as pl
from .stage import WORK,FILES,KEY,ID,TRAIN,Codebook,half,HERE

RAW=[f'f{i}' for i in range(1,6)]
FIELDS=[ID,'item_id__embedding_idx','category_id','target','pos',*RAW]
FEATURES=['category_id','pos','end_gap','rel','size',*RAW]
NEIGH=np.dtype([('q','i4'),('half','i4'),('arm','i4'),('doc','i4'),('hits','i4'),('weight','f4')])
OFFER=np.dtype([('doc','i4'),('item','i4'),('node','i4'),('flags','i4'),('expected','f4')])


def flat(path,docs):
    frame=(pl.scan_parquet(path).filter(pl.col(KEY).is_in(docs[KEY].implode()))
           .select(KEY,*FIELDS).collect().join(docs.select(KEY,'doc'),on=KEY,validate='1:1')
           .with_columns(pl.col('pos').list.max().alias('end'),pl.col(ID).list.len().alias('size')).explode(FIELDS)
           .with_columns((pl.col('end')-pl.col('pos')).alias('end_gap'),(pl.col('pos')/(1+pl.col('end'))).alias('rel')))
    return frame


def train(docs):
    chunks=[]
    for i in np.random.default_rng(731469).choice(len(FILES),16,replace=False):
        chunks.append(flat(FILES[i],docs).select('doc','target',*FEATURES))
    data=pl.concat(chunks)
    for held in range(2):
        train=data.filter((pl.col('doc')%2)!=held)
        model=lgb.train(dict(objective='binary',num_leaves=20,learning_rate=.12,max_bin=64,
                             min_data_in_leaf=180,seed=723,num_threads=3,verbosity=-1,force_col_wise=True),
                        lgb.Dataset(train.select(FEATURES).to_numpy().astype('f4'),train['target'].to_numpy(),
                                    categorical_feature=[0]),num_boost_round=46)
        model.save_model(WORK/f'expected-{held}.txt')
    print('exposure trained',len(data),'candidates',flush=True)


def pack(docs):
    neighbors=np.fromfile(WORK/'neighbors.bin',dtype=NEIGH)
    requested=np.unique(neighbors['doc'])
    small=docs.filter(pl.col('doc').is_in(pl.Series(requested).implode()))
    assert len(small)==len(requested)
    models=[lgb.Booster(model_file=str(WORK/f'expected-{k}.txt')) for k in range(2)]
    code=Codebook(TRAIN)
    # Compact layout in doc order. Keep all item IDs as they appeared, independently of selection.
    total=np.zeros(len(docs),'i8');total[requested]=small.sort('doc')['size'].to_numpy()
    boundaries=np.r_[0,np.cumsum(total)].astype('i8')
    boundaries.tofile(WORK/'offsets.bin')
    packed=np.memmap(WORK/'offers.bin',dtype=OFFER,mode='w+',shape=(int(boundaries[-1]),))
    covered=0;changed=0
    for j,path in enumerate(FILES):
        ff=flat(path,small).sort('doc','pos',ID)
        if not len(ff):continue
        d=ff['doc'].to_numpy().astype(int);p=ff['pos'].to_numpy().astype(int);cats=ff['category_id'].to_numpy()
        item=ff[ID].to_numpy(); y=ff['target'].to_numpy();z=ff.select(FEATURES).to_numpy().astype('f4');prob=np.empty(len(y),'f4')
        for k,model in enumerate(models):
            use=d%2==k
            if use.any():prob[use]=model.predict(z[use],num_threads=3)
        # Rotate response vectors among same-category listings of comparable source position in each display.
        band=np.digitize(p,[2,5,12,24,48,96,180])
        cells=(d.astype('i8')*256+cats.astype('i8')+128)*8+band
        perm=np.lexsort((item,cells));starts=np.r_[0,np.flatnonzero(np.diff(cells[perm]))+1];lens=np.diff(np.r_[starts,len(y)])
        idx=np.arange(len(y))-np.repeat(starts,lens)
        # Joint shift (zero only in singleton cells). Offset uses only the cell identity.
        shift=np.repeat(1+(cells[perm[starts]]*1789 % np.maximum(1,lens-1)),lens)
        rotate=np.empty_like(y);rotate[perm]=y[perm[np.repeat(starts,lens)+(idx+shift)%np.repeat(lens,lens)]]
        assert int(rotate.sum())==int(y.sum())
        start=np.r_[0,np.flatnonzero(np.diff(d))+1];nn=np.diff(np.r_[start,len(d)])
        slots=boundaries[d]+np.arange(len(y))-np.repeat(start,nn)
        assert np.array_equal(total[d[start]],nn)
        out=np.empty(len(y),dtype=OFFER);out['doc']=d;out['item']=item;out['node']=code.nodes(ff['item_id__embedding_idx'],cats)
        out['flags']=half(item).astype('i4')|(y.astype('i4')<<1)|(rotate.astype('i4')<<2)
        out['expected']=prob
        packed[slots]=out
        covered+=len(y);changed+=np.count_nonzero(y!=rotate)
        if (j+1)%128==0:print('packed',j+1,covered,flush=True)
    assert covered==len(packed)
    packed.flush()
    obj=dict(donors_bank=len(docs),unique_retrieved=len(small),retrieved_offers=covered,permuted_label_differences=int(changed),
             neighbors=len(neighbors),multiple_anchor_records=int((neighbors['arm']==0).sum()),mean_anchors_multiple=float(neighbors['hits'][neighbors['arm']==0].mean()))
    (HERE/'inventory.json').write_text(json.dumps(obj,indent=2)+'\n')
    print(obj,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['train','pack']);a=p.parse_args()
    d=pl.read_parquet(WORK/'donors.parquet')
    (train if a.action=='train' else pack)(d)
