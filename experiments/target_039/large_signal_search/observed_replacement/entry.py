import ctypes,json,subprocess
import numpy as np
import polars as pl
from .stage import WORK,HERE,EPOCH

DT=np.dtype([('ix','i4'),('new','i4'),('pos','i2'),('y','i1'),('external','i1')])

def main():
    subprocess.run(['g++','-O3','-mavx2','-std=c++17','-shared','-fPIC',str(HERE/'match.cpp'),'-o',str(WORK/'match.so')],check=True)
    fn=ctypes.CDLL(str(WORK/'match.so')).entrants
    fn.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*6+[ctypes.c_char_p];fn.restype=None
    h=pl.read_parquet(WORK/'transitions.parquet');get=lambda k:np.load(WORK/(k+'.npy'),mmap_mode='r')
    fid=get('feed');both=np.ascontiguousarray(np.searchsorted(fid,h.select('prior_feed','feed_id').to_numpy()),dtype='i4')
    v=[both,*[get(k) for k in ['offsets','item_id','item_id__embedding_idx','pos','target']]]
    fn(len(h),*[x.ctypes.data for x in v],str(WORK/'entrants.bin').encode())
    a=np.fromfile(WORK/'entrants.bin',dtype=DT)
    d=pl.DataFrame(a).with_columns(pl.Series('day',(h['timestamp'].to_numpy()[a['ix']]//86400-EPOCH).astype('i1')))
    e=pl.read_parquet(WORK/'events.parquet').filter(pl.col('age_order')&(pl.col('vis_b')>0)).select('ix','new','pos_b','b','cos','anchors')
    k=['ix','new']
    assert d.select(pl.struct(k).n_unique()).item()==len(d)
    d=d.join(e,on=k,how='left',validate='1:1').with_columns(pl.col('b').is_not_null().alias('replaced'))
    valid=d.filter('replaced')
    assert len(valid)==len(e) and (valid['pos']==valid['pos_b']).all() and (valid['y']==valid['b']).all()
    d.select('ix','new','day','pos','y','external','replaced',
               (pl.col('cos')>=.9).fill_null(False).alias('high_sim'),(pl.col('anchors')>=5).fill_null(False).alias('many_anchors')).sort('day','ix','new').write_parquet(WORK/'entrants.parquet')
    print('All observed entrants',len(d),'replaced',len(e),flush=True)
if __name__=='__main__':main()
