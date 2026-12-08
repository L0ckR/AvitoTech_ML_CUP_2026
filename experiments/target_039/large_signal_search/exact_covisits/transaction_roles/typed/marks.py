"""Attach latest observed marks and fixed within-donor, within-category recency-stratified mark controls."""
import ctypes
import json
import subprocess
import numpy as np
import polars as pl

from .stage import WORK,HERE,H,save


def annotate(which,rows):
    lib=WORK/'marks.so';f=ctypes.CDLL(str(lib)).mark;f.restype=None;f.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*10
    raw=pl.read_parquet(WORK/(which+'.parquet'));source=raw['feed_id'].to_numpy()
    group=np.searchsorted(source,rows[which]);np.testing.assert_array_equal(source[group],rows[which])
    order=np.argsort(group,kind='stable');count=np.bincount(group,minlength=len(source));ptr=np.r_[0,count.cumsum(dtype='i8')]
    A=np.ascontiguousarray(rows['anchor'][order],'i4');C=np.ascontiguousarray(rows['candidate'][order],'i4')
    out=np.full((len(group),12),-1,'i2')
    for q in range(0,len(source),8192):
        end=min(len(source),q+8192);ro=raw[q:end];sl=slice(ptr[q],ptr[end]);n=ro[H[0]].list.len().to_numpy()
        offset=np.r_[0,n.cumsum(dtype='i4')].astype('i4')
        v=[np.ascontiguousarray(ro[k].explode().drop_nulls().to_numpy(),t) for k,t in zip(H,['i4','i1','i1','i1'])]
        assert all(len(x)==offset[-1] for x in v)
        arrays=[np.ascontiguousarray(source[q:end],'i4'),offset,*v,np.ascontiguousarray(ptr[q:end+1]-ptr[q],'i8'),A[sl],C[sl],out[sl]]
        f(len(ro),*[a.ctypes.data for a in arrays])
    reverse=np.argsort(order);out=out[reverse]
    assert (out[:,0]>=0).all() and (which!='donor' or (out[:,1]>=0).all())
    np.save(WORK/(which+'-marks.npy'),out);return out


def main():
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','-fopenmp',str(HERE/'mark.cpp'),'-o',str(WORK/'marks.so')],check=True)
    ed=pl.read_parquet(WORK/'edges.parquet');meta=pl.read_parquet(WORK/'recipient.parquet',columns=['feed_id'])
    rows={k:ed[k].to_numpy() for k in ('candidate','anchor')};rows['donor']=ed['source_feed'].to_numpy();rows['recipient']=meta['feed_id'].to_numpy()[ed['query'].to_numpy()]
    d=annotate('donor',rows);q=annotate('recipient',rows);stats=json.loads((WORK/'edges.json').read_text())
    for ix,B in enumerate(['old','recent']):
        m=ed['bank'].to_numpy()==ix;stats[B].update(donor_changed_anchor_mark=float(np.mean(d[m,2]!=d[m,4])),donor_changed_candidate_mark=float(np.mean(d[m,3]!=d[m,5])),
           recipient_candidate_in_prior_history=int(np.sum(q[m,1]>=0)),recipient_had_observed_later_action=float(np.mean(q[m,6]>=0)),donor_candidate_more_recent=float(np.mean(d[m,1]<d[m,0])),
           anchor_pair_exact_fraction=float(np.mean(d[m,2]==q[m,2])),donor_role_change_fraction=float(np.mean(d[m,2]!=d[m,3])))
    save(HERE/'marks.json',stats);print(stats,flush=True)


if __name__=='__main__':main()
