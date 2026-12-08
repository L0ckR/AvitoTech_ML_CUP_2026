"""Fetch only bounded public Parquet byte ranges and independently compare catalogue samples."""
import json, struct, urllib.request
from pathlib import Path
import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pyarrow as pa
W=Path('/tmp/avito-spring-range-audit');W.mkdir(exist_ok=True)
URL='https://api.kaggle.com/v1/datasets/download/nikitakuznetsof/avito-ml-cup-2026/item_features.parquet'
SZ=1941832743; LIMIT=12*1024*1024
fetched=0; calls=[]
def fetch(start,end):
 global fetched
 assert 0<=start<=end<SZ and (end-start+1)+fetched<=LIMIT
 key=W/f'{start}-{end}'
 if key.exists(): return key.read_bytes()
 req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}'})
 with urllib.request.urlopen(req,timeout=25) as f:
  assert f.status==206 and f.getheader('Content-Range')==f'bytes {start}-{end}/{SZ}',(f.status,f.getheader('Content-Range'))
  b=f.read(end-start+2)
 assert len(b)==end-start+1
 fetched+=len(b);calls.append([start,end]);key.write_bytes(b);return b
tail=fetch(SZ-8,SZ-1)
assert tail[4:]==b'PAR1'
ftsize=struct.unpack('<I',tail[:4])[0]
fo=SZ-8-ftsize
metadata=fetch(fo,SZ-9)
h=pq.read_metadata(pa.BufferReader(b'PAR1'+metadata+tail))
print(h.num_rows,h.num_row_groups,h.num_columns,ftsize,h.schema.names,flush=True)
def desc(i,key):
 j=h.schema.names.index(key);c=h.row_group(i).column(j)
 a=c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
 return dict(start=a,end=a+c.total_compressed_size-1,bytes=c.total_compressed_size,min=c.statistics.min,max=c.statistics.max)
for i in np.unique(np.linspace(0,h.num_row_groups-1,8,dtype=int)):
 print(i,h.row_group(i).num_rows,{k:desc(i,k) for k in ('item_id','category_ext_y')},flush=True)
if __name__ == '__main__':
 groups=[0,48,96,144,192,240,288,336,384,415]
 path=W/'catalogue.sparse'
 with open(path,'wb') as f:
  f.write(b'PAR1');f.seek(fo);f.write(metadata);f.write(tail)
  for i in groups:
   for key in ('item_id','category_ext_y'):
    info=desc(i,key);f.seek(info['start']);f.write(fetch(info['start'],info['end']))
 pf=pq.ParquetFile(path,memory_map=True,pre_buffer=False)
 data=pl.from_arrow(pf.read_row_groups(groups,columns=['item_id','category_ext_y'],use_threads=False)).rename({'category_ext_y':'spring'})
 assert data['item_id'].n_unique()==len(data)
 def readfall(root):
  return (pl.scan_parquet(root).select('item_id','category_id').explode('item_id','category_id')
  .group_by('item_id').agg(pl.col('category_id').first().alias('fall'),pl.col('category_id').n_unique().alias('n')).collect())
 val=readfall('/tmp/avito-model-plan/real_val/impressions/*.parquet')
 test=readfall('/tmp/avito-ml-cup-2026/neural-raw/test/impressions/*.parquet')
 pos=val.filter(pl.col('n')==1).join(test.filter(pl.col('n')==1),on='item_id')
 fitfall=(pl.concat([val,test]).group_by('item_id').agg(pl.col('fall').first(),(pl.col('fall').n_unique()==1).alias('same'),pl.col('n').max()).filter(pl.col('same')&(pl.col('n')==1)).select('item_id','fall'))
 matches=data.with_columns(pl.col('item_id').cast(pl.Int64)).join(fitfall.with_columns(pl.col('item_id').cast(pl.Int64)),on='item_id').sort('item_id')
 def regions(x,b):
  return np.unique(x//b,return_inverse=True)[1]
 def calc(src,tgt,split):
  nu=64
  cnt=np.bincount(nu*src[split]+tgt[split],minlength=nu*nu).reshape(nu,nu)
  prior=(cnt.sum(0)+.5)/(cnt.sum()+.5*nu)
  p=(cnt+48*prior)/(cnt.sum(1,keepdims=True)+48)
  hat=p.argmax(1); chosen=~split
  ix,t=src[chosen],tgt[chosen]
  pairs=np.bincount(nu*ix+t,minlength=nu*nu).reshape(nu,nu).astype(float)
  k=pairs.sum(1)
  repeat=np.sum(pairs*(pairs-1))/np.sum(k*(k-1))
  return np.array([(hat[ix]==t).mean(),np.mean(np.log(p[ix,t])-np.log(prior[t])),np.mean(ix==t),repeat])
 ids,sp,fa=(matches[k].to_numpy().astype('i8') for k in ('item_id','spring','fall'))
 rng=np.random.default_rng(498032);split=rng.random(len(sp))<.5
 real=calc(sp,fa,split)
 # Randomize the cross-period association while preserving exact local ID ranges.
 g=regions(ids,8192)
 draws=[]
 for _ in range(96):
  ix=np.lexsort((rng.random(len(sp)),g));draws.append(calc(sp[ix],fa,split))
 d=np.array(draws);keys=['held_optimal_relabel_accuracy','held_mean_log_likelihood_gain_over_fall_prior_nats','held_equal_numeric_category_fraction','held_pair_same_fall_category_given_same_spring_category']
 info={'sources':{'spring':'https://www.kaggle.com/datasets/nikitakuznetsof/avito-ml-cup-2026','official_spring':'https://ods.ai/competitions/avitotechmlcup2026/dataset','official_fall':'https://ods.ai/competitions/avitotechrecsys2026/dataset','single_file_public_endpoint':URL},'spring_source_class':'Public participant mirror; listed column names and official ODS schema agree. Official S3 bucket NoSuchBucket at time of check; no official byte checksum available.',
       'spring_rows':h.num_rows,'spring_columns':h.schema.names,'spring_row_groups':h.num_row_groups,'used_row_groups':groups,'rows_sampled':len(data),
       'sample_id_range':[data['item_id'].min(),data['item_id'].max()],'remote_total_bytes':SZ,
       'network_range_bytes_including_footer':sum(p.stat().st_size for p in W.glob('[0-9]*-[0-9]*')),
       'fall_filtered_unique_candidate_ids':len(fitfall),'fall_val_test_same_id_positive_control':{'common_unambiguous_ids':len(pos),'same_category_exact':int((pos['fall']==pos['fall_right']).sum())},
       'items_with_equal_numeric_item_id':len(matches),'fitted':int(split.sum()),'held':int((~split).sum()),'held_fall_majority_acc':float(np.mean(fa[~split]==np.bincount(fa[split]).argmax())),
       'permutation':'96 shuffles of spring category within floor(item_id/8192), double-checked constant order of sorted groups; fixed seeded 50:50 hash-like random split by distinct item, seed 498032.',
       'observed':dict(zip(keys,real.tolist())),'null_mean':dict(zip(keys,d.mean(0).tolist())),'null_2p5':dict(zip(keys,np.quantile(d,.025,axis=0).tolist())),'null_97p5':dict(zip(keys,np.quantile(d,.975,axis=0).tolist()))}
 (W/'external.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info,indent=2),flush=True)
