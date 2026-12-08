import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

parser = argparse.ArgumentParser(description='Audit changes across earlier production snapshots')
parser.add_argument('--workdir', type=Path, required=True)
args = parser.parse_args()
OUT = args.workdir
OUT.mkdir(parents=True, exist_ok=True)
INVENTORY=Path('/tmp/avito-hindsight-expanded-039/inventory.json')
MID=int(datetime(2026,9,13,tzinfo=timezone.utc).timestamp())
COLUMNS=['feed_id','user_id','timestamp','user_embedding','history__item_id','history__event_type','history__event_source']
HIST=['history__item_id','history__event_type','history__event_source']
paths=[Path(x['path']) for x in json.loads(INVENTORY.read_text()).values()]
parts=[]
for src in paths:
    part=pl.scan_parquet(src).select(*COLUMNS).filter(pl.col('user_id')>0).with_columns(
        pl.col(HIST).list.head(64)
    ).collect()
    if part['user_embedding'].list.len().min() != 128 or part['user_embedding'].list.len().max() != 128:
        raise ValueError(f'Malformed user embeddings in {src}')
    parts.append(part)
data=pl.concat(parts).sort('user_id','timestamp','feed_id')
del parts
if data['feed_id'].n_unique()!=len(data):
    raise ValueError('Repeated source feed ID')
ids,ts = data['user_id'].to_numpy(),data['timestamp'].to_numpy()
collision = np.flatnonzero((ids[:-1]==ids[1:]) & (ts[:-1]==ts[1:]))
unique_time=np.ones(len(ids),dtype=bool)
unique_time[collision]=False
unique_time[collision+1]=False
pair=np.flatnonzero((ids[:-1]==ids[1:]) & unique_time[:-1] & unique_time[1:])
du=ts[pair+1]-ts[pair]
emb=data['user_embedding'].cast(pl.Array(pl.Int8,128)).to_numpy()
report={'parts':len(paths),'known_feeds':len(ids),'known_users':int(np.unique(ids).size),
        'temporally_unambiguous_pairs':len(pair),'known_users_in_pairs':int(np.unique(ids[pair]).size),'timestamp_min':int(ts.min()), 'timestamp_max':int(ts.max()),
        'midpoint': MID, 'scope':{}}

def anchor_length(row_a,row_b):
    a=list(zip(*row_a))
    b=list(zip(*row_b))
    if len(a)<8 or len({x[0] for x in a[:8] if x[0]>0})<3:
        return None
    hits=[offset for offset in range(len(b)-7) if b[offset:offset+8]==a[:8]]
    return hits[0] if len(hits)==1 else None

for name, scope in [
    ('all', np.ones(len(pair),dtype=bool)),
    ('1h', du<=3600),
    ('1d', du<=86400),
    ('1h_early', (du<=3600)&(ts[pair]<MID)&(ts[pair+1]<MID)),
    ('1h_late',(du<=3600)&(ts[pair]>=MID)),
]:
    i=pair[scope]
    a,b=emb[i].astype(np.float32),emb[i+1].astype(np.float32)
    norm_a,norm_b=np.linalg.norm(a,axis=1),np.linalg.norm(b,axis=1)
    usable=(norm_a>0)&(norm_b>0)
    changed=(a!=b).any(axis=1)
    direction=1-(a[usable]*b[usable]).sum(axis=1)/(norm_a[usable]*norm_b[usable])
    valid_changed=changed[usable]
    ri={'pairs':len(i),'users':int(np.unique(ids[i]).size),'nonzero_pairs':int(usable.sum()),'distinct_byte_pairs':int(changed.sum()),
        'nonzero_distinct_byte_pairs':int((usable&changed).sum()),
        'cos_distance_qs':[float(x) for x in np.quantile(direction,[.5,.9,.95,.99,1])],
        'changed_cos_distance_qs':[float(x) for x in np.quantile(direction[valid_changed],[.5,.9,.95,.99,1])] if valid_changed.any() else [],
        'max_abs_byte_change':int(np.max(np.abs(a-b)))}
    i_with_change=i[usable&changed]
    if name.startswith('1h') or name=='1d':
        example=[]
        for p,q in zip(data[i].select(HIST).iter_rows(),data[i+1].select(HIST).iter_rows()):
            example.append(anchor_length(p,q))
        anchored=np.array([q is not None for q in example],dtype=bool)
        novel=np.array([q is not None and q>0 for q in example],dtype=bool)
        ri.update(exact_history_anchor_pairs=int(anchored.sum()),new_prefix_pairs=int(novel.sum()),
                  nonzero_embedding_changed_with_new_prefix=int((novel&usable&changed).sum()),
                  nonzero_embedding_changed_with_anchor=int((anchored&usable&changed).sum()))
        pl.DataFrame({'prior_feed': data[i]['feed_id'], 'later_feed': data[i+1]['feed_id'],
                      'user_id': ids[i], 'prior_ts':ts[i], 'later_ts':ts[i+1],
                      'has_anchor':anchored, 'new_prefix':novel,
                      'embedding_changed':changed,'both_nonzero':usable}).write_parquet(OUT/f'{name}-members.parquet')
    report['scope'][name]=ri
(OUT/'coverage.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print(json.dumps(report,indent=2))
