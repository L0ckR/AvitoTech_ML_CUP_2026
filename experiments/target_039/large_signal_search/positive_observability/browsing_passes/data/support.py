"""Distinguish changing a real bracket from selecting a different menu in the null arm."""
import numpy as np
from .pairs import name,ORIGIN,write


def main():
    raw=np.load(ORIGIN/'recovered-zeros'/'occurrences.npy');feed,n=np.unique(raw[:,4],return_counts=True)
    data=[];bits=24
    for k in ('real','sham','conditional_sham'):
        p=np.load(name(k,'passes'))
        f=p['feed'];l=p['left_slot'];r=p['right_slot'];assert max(l.max(),r.max())<4096
        code=(f.astype('i8')<<bits)|(l.astype('i8')<<12)|r
        assert len(np.unique(code))==len(code)
        ix=np.searchsorted(feed,f);np.testing.assert_array_equal(feed[ix],f)
        off=p['offset'];z=p['recovery']
        cum=np.r_[0,np.cumsum(z==0,dtype='i4')];inside=cum[off[1:]]>cum[off[:-1]]
        data.append(dict(f=f,n=n[ix],u=p['uid'],id=code,adj=p['raw_adjacent'],split=p['split'],inside=inside,gap=p['gap']))
    result={}
    for ctrl in ('sham','conditional_sham'):
        other=data[1 if ctrl=='sham' else 2];out={}
        for phase,side in [('all',0),('early',1),('late',2)]:
            for multiplicity,num in [('two',2),('three_plus',3),('all',0)]:
                scores=[]
                for d in (data[0],other):
                    m=d['adj']&d['inside']
                    if side:m&=d['split']==side
                    if num:m&=(d['n']==2 if num==2 else d['n']>=3)
                    scores.append((d['id'][m],d['f'][m],d['u'][m]))
                a,b=scores
                common=np.intersect1d(a[1],b[1]);ia=np.isin(a[1],common);ib=np.isin(b[1],common)
                a0=a[0][ia];b0=b[0][ib]
                diff=np.unique(np.setxor1d(a0,b0)>>bits);shared=np.intersect1d(a0,b0)
                out[phase+'_'+multiplicity]=dict(real_feeds=len(np.unique(a[1])),sham_feeds=len(np.unique(b[1])),common_feeds=len(common),
                   same_active_interval_sets=len(common)-len(diff),different_active_interval_sets=len(diff),shared_pairs_on_common=len(shared),
                   real_only_pairs=len(a0)-len(shared),sham_only_pairs=len(b0)-len(shared),
                   distinct_buyers_with_different_sets=len(np.unique(a[2][np.isin(a[1],diff)])))
        result[ctrl]=out
    write('common-menus',result);print(result['sham'],flush=True)
if __name__=='__main__':main()
