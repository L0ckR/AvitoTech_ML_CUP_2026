"""Independently recompute all candidate scores in selected real validation feeds and exercise the cap."""
import json
import time
from collections import defaultdict
import numpy as np
from .build import HERE,WORK,PARTS,arr,atomic_json,inventory,library,reader


def cap_fixture():
    api,_=library()
    total=3011
    owner=np.arange(1,total+1,dtype='i4')
    clock=np.arange(total,dtype='i4')
    times=np.array([3005],'i4')
    feed=np.arange(total,dtype='i4')
    sel=np.arange(total,dtype='i4')
    offsets=np.arange(0,2*total+1,2,dtype='i4')
    source=np.tile([41,51],total).astype('i4')
    # Only one of the oldest potential witnesses contributes. It enters the true capped set
    # after excluding own owner and future rows, but is outside the initial unfiltered 3,000.
    source[1::2]=61
    source[2*5+1]=51
    keys=np.array([41],'i4');idx=api.new_index(keys,1)
    try:
        api.append(idx,sel,len(sel),owner,clock,feed,offsets,source);api.finalize(idx)
        y=np.zeros((1,4),'f4');audit=np.zeros(3,'i8')
        o=np.array([0,1],'i4')
        api.query(idx,1,owner[20:21],times,o,keys,o,np.array([51],'i4'),y,audit)
        np.testing.assert_allclose(y[0],[1.,3000.,1/np.sqrt(3001.),1.],atol=1e-7)
        assert audit.tolist()==[1,6,1]
        return dict(scored_fields=y[0].tolist(),skipped_or_truncated=audit.tolist())
    finally:api.free_index(idx)


def scalar():
    k=0;take=np.arange(0,len(arr('val',k,'feed')),23,dtype='i4')
    val=inventory('val');train=inventory('train')
    o,h=reader(val,'val',k);co=arr('val',k,'offset')
    uid=arr('val',k,'uid');times=arr('val',k,'timestamp');iid=arr('val',k,'iid')
    rids=[];feed_of=[];query=defaultdict(list);weights={}
    for f in take:
        w={}
        for pos,anchor in enumerate(h[o[f]:o[f+1]].tolist()):
            if anchor>0:w.setdefault(anchor,pos)
        weights[f]=w
        for j in range(co[f],co[f+1]):
            query[int(iid[j])].append(len(rids));rids.append(j);feed_of.append(f)
    terms=np.array(sorted(query),'i4');distinct={}
    for p in PARTS:
        us,ts,fs=(arr('train',p,s) for s in ('uid','timestamp','feed'))
        for j,(u,t,f) in enumerate(zip(us.tolist(),ts.tolist(),fs.tolist())):
            if u>0:
                key=(t,f,p,j)
                if u not in distinct or key>distinct[u]:distinct[u]=key
    bypart=defaultdict(list)
    for u,(t,f,p,j) in distinct.items():bypart[p].append((j,u,t))
    out=np.zeros((len(rids),4))
    for p in PARTS:
        off,hs=reader(train,'train',p)
        where=np.searchsorted(terms,hs);rows=np.flatnonzero(terms[np.minimum(where,len(terms)-1)]==hs)
        docs=np.searchsorted(off[1:],rows,'right')
        active={j:(u,t) for j,u,t in bypart[p]}
        for rr,doc in zip(rows.tolist(),docs.tolist()):
            if doc not in active:continue
            du,dt=active[doc]; candidate=int(hs[rr]);seq_pos=rr-int(off[doc])
            history=hs[max(off[doc],rr-20):min(off[doc+1],rr+21)]
            first=max(-20,-seq_pos)
            for row in query[candidate]:
                q=feed_of[row];w=weights[q]
                if not w or dt>=times[q] or du==uid[q]:continue
                out[row,1]+=1
                for distance,anchor in enumerate(history.tolist(),first):
                    if anchor!=candidate and anchor in w:
                        out[row,0]+=.95**w[anchor]/abs(distance)
                        out[row,3]=max(out[row,3],w[anchor]<32)
    assert out[:,1].max()<3000
    out[:,2]=out[:,0]/np.sqrt(out[:,1]+1)
    original=np.load(WORK/'val-000.npy',mmap_mode='r')[rids]
    np.testing.assert_array_equal(original,out.astype('f4'))
    return dict(real_feeds=len(take),rows=len(rids),seen=int((out[:,1]>0).sum()),near=int((out[:,0]>0).sum()),
                maximum_float32_error=float(np.abs(original-out.astype('f4')).max()))


if __name__=='__main__':
    start=time.monotonic()
    report=dict(fixture=cap_fixture(),real=scalar(),seconds=time.monotonic()-start)
    atomic_json(HERE/'verified.json',report);print(json.dumps(report))
