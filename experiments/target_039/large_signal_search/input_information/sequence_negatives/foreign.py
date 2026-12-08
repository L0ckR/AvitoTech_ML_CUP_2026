"""Past menus from completely different buyers are exposed alternatives, not query-buyer skips."""
import ctypes
import subprocess
import numpy as np
from ...sequential_transducer.data import ROOT,vectors
from .stage import HERE,WORK,CUT,write
from .assess import pre_cut_buyers,hash64,scores,summary,controls


def main():
    rows=np.memmap(WORK/'foreign.bin','i4',mode='r').reshape(-1,12)
    keys,lookup=np.unique(rows[:,0],return_inverse=True)
    blocked=np.unique(rows[:,3]).astype('i4')
    fields=('feed','uid','timestamp','offset','iid','idx','cat','pos','target','size')
    data=[[np.load(p/(k+'.npy'),mmap_mode='r') for k in fields] for p in sorted((ROOT/'train').glob('[0-9][0-9][0-9]'))]
    counts=np.array([len(p[0]) for p in data],dtype='i4')
    table=np.array([[x.ctypes.data for x in p] for p in data],dtype=np.uintp)
    dest=np.zeros((len(keys),15),'i4');so=WORK/'foreign.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'foreign.cpp'),'-o',str(so)],check=True)
    fn=ctypes.CDLL(str(so)).earlier;ptr=ctypes.c_void_p;num=ctypes.c_int
    fn.argtypes=[ptr,ptr,num,num,ptr,num,ptr,num,ptr];fn.restype=None
    fn(table.ctypes.data,counts.ctypes.data,len(data),CUT,keys.ctypes.data,len(keys),blocked.ctypes.data,len(blocked),dest.ctypes.data)
    chosen=dest[lookup]
    note=dict(later_bracketed_unique_fresh_occurrences=len(rows),different_target_item_ids=len(keys),blocked_query_buyers=len(blocked),
         with_exact_item_exposed_in_earlier_foreign_menu=int((chosen[:,0]>0).sum()),with_item_chosen_there=int((chosen[:,1]>0).sum()),
         earlier_foreign_menu_samecat_three_distinct_zero_within10=int((chosen[:,2]>0).sum()))
    supported=chosen[:,2]>0
    cat_ok=chosen[:,6]==rows[:,2]
    vector_ok=chosen[:,7]==rows[:,1]
    note.update(chosen_foreign_menu_other_category=int((supported&~cat_ok).sum()),
                chosen_foreign_menu_different_vector_index=int((supported&~vector_ok).sum()),
                earlier_foreign_menu_with_stable_item_fields=int((supported&cat_ok&vector_ok).sum()))
    valid=supported&cat_ok&vector_ok&(rows[:,8]>=0)&~np.isin(rows[:,3],pre_cut_buyers())
    ix=np.flatnonzero(valid)
    rnd=hash64(rows[ix,6].astype('u8')*np.uint64(2**32)+rows[ix,0].astype('u8'))
    order=ix[np.lexsort((rnd,rows[ix,3]))];pick=order[np.r_[True,np.diff(rows[order,3])!=0]]
    v,consumer=chosen[pick],rows[pick]
    assert (v[:,4]<CUT).all() and (consumer[:,4]>=CUT).all() and (v[:,3]!=consumer[:,3]).all()
    assert np.all(v[:,6]==consumer[:,2]) and np.all(v[:,7]==consumer[:,1])
    items=np.column_stack((v[:,7],v[:,9:12]));history=consumer[:,8:12]
    # Same-buyer true response is unavailable. This compares pseudo-negatives only.
    r=np.memmap(WORK/'paired.bin','i4',mode='r').reshape(-1,18)
    st=np.r_[0,np.flatnonzero(np.any(r[1:,[2,5]]!=r[:-1,[2,5]],axis=1))+1]
    prior=r[st[r[st,4]<CUT]]
    head=np.zeros((len(consumer),18),'i4');head[:,0]=consumer[:,3];head[:,3]=consumer[:,4]
    head[:,9]=consumer[:,2];head[:,12:16]=history
    alt,ok=controls(prior,head)
    bank=vectors('train');above=(v[:,12:15]<v[:,8,None])[ok]
    real=scores(bank,items[ok],history[ok]);sham=scores(bank,items[ok],alt[ok])
    note.update(independent_later_buyers=int(ok.sum()),real=summary(real,above),sham=summary(sham,above))
    top=bank[items[ok]].astype('f4')
    top/=np.maximum(np.linalg.norm(top,axis=-1,keepdims=True),1)
    similarity=(top[:,0,None,:]*top[:,1:,:]).sum(-1)
    hard=(similarity>=.85).all(1)
    noprev=~(items[ok,:,None]==history[ok,None,:]).any((1,2))
    note['fixed_three_all_cos85']=dict(count=int(hard.sum()),real=summary(real[hard],above[hard]),sham=summary(sham[hard],above[hard]))
    note['none_among_4_prior_anchors']=dict(count=int(noprev.sum()),real=summary(real[noprev],above[noprev]),sham=summary(sham[noprev],above[noprev]))
    np.savez(WORK/'foreign-matched.npz',target=consumer[ok],donor=v[ok],matched_prefix=alt[ok])
    write('foreign-results.json',note);print(note,flush=True)
if __name__=='__main__':main()
