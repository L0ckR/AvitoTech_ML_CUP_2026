from . import external_catalogue as m
import struct, json
from pathlib import Path
import numpy as np
import polars as pl
import pyarrow.parquet as pq
W=m.W
groups=[0,96,240,384]
with open(W/'catalogue.sparse','r+b') as f:
 for i in groups:
  info=m.desc(i,'sid_0_y');f.seek(info['start']);f.write(m.fetch(info['start'],info['end']))
pf=pq.ParquetFile(W/'catalogue.sparse',memory_map=True,pre_buffer=False)
spring=pl.from_arrow(pf.read_row_groups(groups,columns=['item_id','sid_0_y'],use_threads=False)).rename({'sid_0_y':'sid'})
testpath=Path('/tmp/avito-ml-cup-2026/neural-raw/test')
fall=(pl.scan_parquet(str(testpath/'impressions/*.parquet')).select('item_id','category_id','item_id__embedding_idx')
      .explode('item_id','category_id','item_id__embedding_idx').filter(pl.col('item_id__embedding_idx')>=0)
      .group_by('item_id').agg(pl.col('category_id').first().alias('c'),pl.col('item_id__embedding_idx').first().alias('ix'),
                 pl.col('category_id').n_unique().alias('nc'),pl.col('item_id__embedding_idx').n_unique().alias('ni'))
      .filter((pl.col('nc')==1)&(pl.col('ni')==1)).collect())
x=spring.with_columns(pl.col('item_id').cast(pl.Int32)).join(fall,on='item_id').sort('item_id')
ids,sid,cat,ix=(x[k].to_numpy().astype(int) for k in ['item_id','sid','c','ix'])
rng=np.random.default_rng(415036);fit=rng.random(len(x))<.5
meta=json.loads((testpath/'item_embeddings/data.meta').read_text());v=np.memmap(testpath/'item_embeddings/data.memmap',mode='r',dtype=np.int8,shape=tuple(meta['shape']))
z=v[ix].astype('f4'); assert np.all(z.any(1));z/=np.linalg.norm(z,axis=1,keepdims=True)
def centroids(z,group,fit,n):
 m=np.zeros((n,z.shape[1]),dtype='f4');np.add.at(m,group[fit],z[fit])
 return m,np.bincount(group[fit],minlength=n).astype('f4')[:,None]
cm,cn=centroids(z,cat,fit,64);res=z-(cm/cn.clip(1))[cat]
def agreement(z,labels):
 m,n=centroids(z,labels,fit,1024);prior=z[fit].mean(0);center=(m+8*prior)/(n+8)-prior
 return float(np.einsum('ij,ij->i',z[~fit],center[labels[~fit]]).mean(dtype=float))
real=np.array([agreement(z,sid),agreement(res,sid)])
draws=[]
for _ in range(64):
 p=np.lexsort((rng.random(len(ids)),ids//8192))
 draws.append([agreement(z,sid[p]),agreement(res,sid[p])])
d=np.array(draws);fields=['raw_vectors','subtract_early_mean_by_autumn_category']
fr=lambda row:dict(zip(fields,row.tolist()))
out=json.loads((W/'external.json').read_text())
out['semantic_replay']={'spring_sid':'sid_0_y','row_groups':groups,'pairs_numeric_id_to_test_vector':len(ix),'fit':int(fit.sum()),'held':int((~fit).sum()),
'number_different_spring_sid':int(np.unique(sid).size),'definition':'Out-of-item held mean of dot(unit autumn vector, early same-SID mean minus global early mean); means shrink by 8. Within-category variant subtracts early mean vector for each autumn category before both fitting and scoring.',
'randomization':'64 shuffles spring SID within item_id // 8192, fixed seed 415036. Zero/random expectation corresponds to no held geometric information.',
'observed':fr(real),'null_mean':fr(d.mean(0)),'null_2p5':fr(np.quantile(d,.025,axis=0)),'null_97p5':fr(np.quantile(d,.975,axis=0))}
out['network_range_bytes_including_footer_and_sid']=sum(p.stat().st_size for p in W.glob('[0-9]*-[0-9]*'))
out['original_s3_error']={'status':404,'xml_code':'NoSuchBucket','checked_utc':'2026-11-20'}
(W/'external.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['semantic_replay'],indent=2),flush=True)
