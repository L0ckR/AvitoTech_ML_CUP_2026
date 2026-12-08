import subprocess,ctypes,json
import numpy as np
import polars as pl
from .stage import WORK,HERE,EPOCH,COLS
from ..market.graph import RAW_TRAIN,embeddings
from ..choice_expert.data import WORK as CHOICES

DT=np.dtype([('ix','i4'),('old','i4'),('new','i4'),('anchors','i4'),('pos_a','i2'),('pos_b','i2'),
    ('a','i1'),('b','i1'),('vis_a','i1'),('vis_b','i1'),('cos','f4'),('fine','i4')])
def stage():
    subprocess.run(['g++','-O3','-mavx2','-std=c++17','-shared','-fPIC',str(HERE/'match.cpp'),'-o',str(WORK/'match.so')],check=True)
    fn=ctypes.CDLL(str(WORK/'match.so')).build
    fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*9+[ctypes.c_char_p,ctypes.c_void_p]
    u=pl.read_parquet(WORK/'transitions.parquet')
    get=lambda k:np.load(WORK/(k+'.npy'),mmap_mode='r')
    fid=get('feed');both=np.ascontiguousarray(np.searchsorted(fid,u.select('prior_feed','feed_id').to_numpy()),dtype='i4')
    np.testing.assert_array_equal(fid[both],u.select('prior_feed','feed_id').to_numpy())
    rq=np.load('/tmp/avito-revisit-duels/rq-train.npy',mmap_mode='r')
    emb=embeddings(RAW_TRAIN);assert emb.dtype==np.int8 and rq.dtype==np.int16
    raw=[both,get('offsets'),get('item_id'),get('item_id__embedding_idx'),get('category_id'),get('pos'),get('target'),emb,rq]
    count=np.zeros(4,'i8');p=WORK/'match.bin'
    assert fn(len(u),*[x.ctypes.data for x in raw],str(p).encode(),count.ctypes.data)
    a=np.fromfile(p,dtype=DT);assert len(a)==count[-1]
    result=pl.DataFrame(a).with_columns(pl.Series('uid',u['user_id'].to_numpy()[a['ix']]),
             pl.Series('day',(u['timestamp'].to_numpy()[a['ix']]//86400-EPOCH).astype('i1')),
             pl.Series('prior_day',(u['prior_timestamp'].to_numpy()[a['ix']]//86400-EPOCH).astype('i1')))
    day=get('first_day')
    result=result.with_columns(pl.Series('age_order',day[a['new']]>day[a['old']]))
    assert np.all(day[a['new']]<=result['day'].to_numpy()) and np.all(day[a['old']]<=result['prior_day'].to_numpy())
    assert result.select(pl.struct('ix','new').n_unique()).item()==len(result)
    assert result.select(pl.struct('ix','old').n_unique()).item()==len(result)
    result.sort('day','uid','new','old').write_parquet(WORK/'events.parquet')
    report=dict(eligible_buyers_two_anchors=int(count[0]),new_items_in_these_menus=int(count[1]),old_items_in_these_menus=int(count[2]),all_mutual_links=len(result),groups={})
    for name,group in [('all',result),('newer',result.filter('age_order')),
                      ('newer_viewed',result.filter(pl.col('age_order')&(pl.col('vis_a')>=1)&(pl.col('vis_b')>=1))),
                      ('newer_verified',result.filter(pl.col('age_order')&(pl.col('vis_a')==2)&(pl.col('vis_b')==2)))]:
        links=group.group_by('old','new').len()
        report['groups'][name]=dict(records=len(group),users=group['uid'].n_unique(),exact_routes=len(links),
            routes_seen_twice=int((links['len']>=2).sum()),routes_seen_three_times=int((links['len']>=3).sum()),
            old_selected=int(group['a'].sum()),new_selected=int(group['b'].sum()),both_selected=int((group['a']*group['b']).sum()),
            median_similarity=float(group['cos'].median()),median_anchors=float(group['anchors'].median()))
    print(report,flush=True)
    (HERE/'matching.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':stage()
