"""Raw lists only. Never load an outcome column in the bank or in a query."""
from pathlib import Path
import json
import numpy as np
import polars as pl
from ..release.features import raw,VAL,TEST
from ..recent.data import WORK as RECENT
from ..data import SHARED
from ...shared_assortment.stage import DONOR_END
from ...positive_observability.data.stage import WORK as PACK,load_shard
from ...input_information.sequence_negatives.assess import hash64
from ...input_information.sequence_negatives.choice_pilot.data import ARCHIVE

HERE=Path(__file__).parent;WORK=Path('/tmp/avito-validation-donors')
def save(k,x):
    (HERE/(k+'.json')).write_text(json.dumps(x,indent=2,allow_nan=False,default=lambda a:a.item())+'\n')

def flat(lists):
    return np.concatenate(lists).astype('i4'),np.r_[0,np.cumsum([len(z) for z in lists])].astype('i8')

def times(z):
    return [int(np.min(z)),int(np.max(z))]

def queries():
    arc=np.load(ARCHIVE);out={}
    for name,path in [('val',VAL),('test',TEST)]:
        meta,items,hist,n,h=raw(path);f,u,t=[meta[c].to_numpy().astype('i4') for c in ('feed_id','user_id','timestamp')]
        ip=np.r_[0,n.cumsum()].astype('i8');hp=np.r_[0,h.cumsum()].astype('i8')
        block=np.full(len(t),5 if name=='test' else -1,'i4')
        if name=='val':
            np.testing.assert_array_equal(f,arc['f'][arc['off'][:-1]]);np.testing.assert_array_equal(items,arc['i'])
            np.testing.assert_array_equal(t,arc['t'][arc['off'][:-1]])
            ids=np.where(arc['fit'])[0];half=np.median(t[ids]);block[ids]=np.where(t[ids]<=half,0,1)
            for k,j in [('cal',2),('early',3),('late',4)]:block[arc[k]]=j
        np.savez(WORK/(name+'-query.npz'),f=f,u=u,t=t,ip=ip,hp=hp,items=items,hist=hist,block=block)
        out[name]=(f,u,t,hp,hist,block)
    return out

def main():
    WORK.mkdir(exist_ok=True);qs=queries();f,u,t,hp,hist,block=qs['val']
    usable=np.flatnonzero((u>0)&(np.diff(hp)>0));sort=usable[np.lexsort((f[usable],t[usable],u[usable]))]
    keep=np.r_[True,(u[sort][1:]!=u[sort][:-1])|(t[sort][1:]!=t[sort][:-1])]
    vx=sort[keep];du=u[vx];publish=t[vx];dv=[hist[hp[q]:hp[q+1]] for q in vx]
    bound=np.full(len(vx),np.iinfo('i4').max,'i4');same=(du[:-1]==du[1:]);bound[:-1][same]=publish[1:][same]
    fixed=np.zeros(len(vx),bool)
    for k in range(5):
        ix=np.flatnonzero(block[vx]==k);last=ix[np.r_[du[ix][1:]!=du[ix][:-1],True]];fixed[last]=True
    # A fresh but unused train snapshot supplies an independent bank of the SAME cardinality and length.
    register=np.load(PACK/'roster.npz');look=register['look'];span=register['starts']
    tables=[load_shard(j,('feed','uid','timestamp')) for j in range(512)]
    tf,tu,tt=[np.concatenate([r[i] for r in tables]) for i in range(3)]
    assert span[-1]==len(tf)
    existing=np.concatenate([pl.read_parquet(p/'donors.parquet',columns=['feed_id'])['feed_id'].to_numpy() for p in (SHARED,RECENT)])
    raw_i=np.flatnonzero((look>=0)&(tt>=DONOR_END)&(tu>0)&~np.isin(tf,existing))
    by=raw_i[np.lexsort((tf[raw_i],-tt[raw_i],tu[raw_i]))];by=by[np.r_[True,tu[by][1:]!=tu[by][:-1]]]
    assert len(by)>len(vx)
    # Hash order avoids preferentially picking low-ID buyers within an exact richness class.
    by=by[np.argsort(hash64(tu[by].astype('u8')+530837))]
    bank=np.load(PACK/'history-tokens.npy',mmap_mode='r');ln=np.load(PACK/'history-length.npy',mmap_mode='r')
    def docs(j):
        ix=look[j];v=(bank[ix,:ln[ix]]&0xffffffff).astype('i4');return np.unique(v[v>0])
    buckets={}
    for j in by:
        dh=docs(j)
        if len(dh):buckets.setdefault(len(dh),[]).append(j)
    ordered=np.argsort(hash64(f[vx].astype('u8')+34820));control=np.empty(len(vx),'i4')
    for j in ordered:
        n=len(dv[j]);k=n if n in buckets else min(buckets,key=lambda z:(abs(z-n),z))
        control[j]=buckets[k].pop()
        if not buckets[k]:del buckets[k]
    cv=[docs(j) for j in control]
    assert not np.intersect1d(tf[control],existing).size and len(np.unique(tu[control]))==len(control)
    assert np.all(tt[control]<min(publish)) and not np.intersect1d(tu[control],du).size
    v,vp=flat(dv);c,cp=flat(cv)
    # Group by publication time, preserving the marginals of available items at each time exactly.
    sc=v.copy();owner=np.repeat(np.arange(len(vx)),np.diff(vp));rowtimes=publish[owner]
    ix=np.argsort(rowtimes,kind='stable');starts=np.r_[0,1+np.flatnonzero(rowtimes[ix][1:]!=rowtimes[ix][:-1]),len(ix)]
    rng=np.random.default_rng(713991)
    for lo,hi in zip(starts[:-1],starts[1:]):
        part=ix[lo:hi];sc[part]=v[rng.permutation(part)]
    np.savez(WORK/'bank.npz',u=du,ts=publish,valid_through=bound,fixed=fixed.astype('i4'),block=block[vx],
             donor_feed=f[vx],source_ix=vx,train_u=tu[control],train_t=tt[control],train_f=tf[control],
             val=v,val_ptr=vp,train=c,train_ptr=cp,sham=sc,sham_ptr=vp)
    diff=np.abs(np.diff(cp)-np.diff(vp))
    save('bank',dict(documents=len(vx),buyers=len(np.unique(du)),candidates_recent_unused_train_buyers=len(by),val_input_times=times(publish),
        control_train_times=times(tt[control]),median_length_difference=float(np.median(diff)),max_length_difference=int(diff.max()),
        matched_exact_size=int((diff==0).sum()),val_distinct_edges=len(v),train_distinct_edges=len(c),
        train_control_in_current_recent_bank_same_buyer=int(np.isin(tu[control],pl.read_parquet(RECENT/'donors.parquet',columns=['user_id'])['user_id']).sum()),
        duplicate_docs_at_same_time_skipped=int((~keep).sum()),static_fixed_donors={str(k):int(np.sum(fixed&(block[vx]==k))) for k in range(5)},
        test_query_times=times(qs['test'][2]),known_val_donors_who_also_have_a_test_query=int(len(np.intersect1d(du,qs['test'][1])))))
    print('bank',len(vx),len(by),int((diff==0).sum()),flush=True)
if __name__=='__main__':main()
