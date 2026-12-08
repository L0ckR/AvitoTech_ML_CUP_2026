"""Find crossed demonstrated preferences across independent buyers receiving comparable complete menus."""
import json
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from .data import HERE,WORK,TOPICS,CUTOFF


def normalize(x):
    f=x.tocsr().astype('f4');s=np.asarray(f.sum(1)).ravel()
    return f.multiply(1/np.maximum(s,1e-9)[:,None]).tocsr()

def main():
    rng=np.random.default_rng(739144);d=dict(np.load(WORK/'train.npz'));cnt=sparse.load_npz(WORK/'count.npz');obs=sparse.load_npz(WORK/'positive.npz');expected=sparse.load_npz(WORK/'exposure.npz');obs.eliminate_zeros()
    assert np.array_equal(cnt.indices,expected.indices) and np.array_equal(cnt.indptr,expected.indptr)
    menu=normalize(cnt); h=menu.copy();h.data=np.sqrt(h.data)
    proj=h@rng.normal(size=(TOPICS,16)).astype('f4')*.25
    demo=[];attr=[]
    for r in range(len(d['ts'])):
        st,en=obs.indptr[r:r+2]
        if en-st!=1:continue
        target=obs.indices[st];a,b=cnt.indptr[r:r+2];nodes=cnt.indices[a:b]
        if len(nodes)<2:continue
        pp=expected.data[a:b].clip(.001);nn=cnt.data[a:b]
        x=np.searchsorted(nodes,target);other=np.flatnonzero(nodes!=target)
        priority=np.log(pp[other])+.30*rng.random(len(other))
        for j in other[np.argsort(-priority)[:7]]:
            lo,hi=sorted((x,j));demo.append((r,nodes[lo],nodes[hi],int(lo==x)))
            attr.append((np.log(pp[lo]/pp[hi]),np.log(nn[lo]/nn[hi])))
    demo=np.asarray(demo,'i4');attr=np.asarray(attr,'f4');print('Choice orientation records',len(demo),flush=True)
    rr,xx,yy,lbl=demo.T;key=(xx.astype('i8')*TOPICS+yy)*2+(d['ts'][rr]>=CUTOFF);order=np.argsort(key,kind='stable')
    start=np.flatnonzero(np.r_[True,key[order][1:]!=key[order][:-1]]);ends=np.r_[start[1:],len(key)];pair=[]
    pos=np.column_stack((proj[rr],.52*attr[:,0],.35*attr[:,1],.34*np.log1p(d['size'][rr]))).astype('f4')
    for s,e in zip(start,ends):
        g=order[s:e];l=g[lbl[g]==1];r=g[lbl[g]==0]
        if not len(l) or not len(r):continue
        # Query both directions. A frequent menu should not endlessly reuse one popular buyer.
        for ref,target,rev in [(l,r,False),(r,l,True)]:
            if len(target)==1:match=np.full(len(ref),target[0]);dist=np.linalg.norm(pos[ref]-pos[match],axis=1)
            else:
                k=cKDTree(pos[target]);dist,idx=k.query(pos[ref]);match=target[idx]
            pair.append(np.column_stack((match,ref) if rev else (ref,match)))
    pair=np.unique(np.vstack(pair),axis=0);pieces=[]
    for a in range(0,len(pair),20000):
        l,r=pair[a:a+20000].T;u,v=rr[l],rr[r];aff=np.asarray(h[u].multiply(h[v]).sum(1)).ravel()
        exp=attr[l,0]-attr[r,0];supply=attr[l,1]-attr[r,1]
        ok=(aff>=.65)&(np.abs(exp)<=1.5)&(np.abs(supply)<=1.2)&(np.abs(np.log((d['size'][u]+1)/(d['size'][v]+1)))<=.75)
        quality=aff-.12*np.abs(exp)-.08*np.abs(supply)
        pieces.append((np.c_[u[ok],v[ok],xx[l][ok],yy[l][ok]].astype('i4'),np.c_[aff[ok],exp[ok],supply[ok],quality[ok]].astype('f4')))
    ids=np.concatenate([q[0] for q in pieces]);stat=np.concatenate([q[1] for q in pieces]);used=np.zeros(len(d['uid']),bool);keep=[]
    for j in np.argsort(-stat[:,-1],kind='stable'):
        u,v=ids[j,:2]
        if not used[u] and not used[v]:
            used[u]=used[v]=True;keep.append(j)
    ids=ids[keep];stat=stat[keep];held=d['ts'][ids[:,0]]>=CUTOFF
    assert np.all(held==(d['ts'][ids[:,1]]>=CUTOFF)) and len(np.unique(ids[:,:2]))==ids[:,:2].size
    np.savez(WORK/'crossover.npz',rows=ids,properties=stat,held=held)
    report=dict(profile_feeds=len(d['feed']),source_candidate_rows=int(d['size'].sum()),proposals=len(pair),eligible_proposals=sum(len(x[0]) for x in pieces),single_response_topic_feeds=int(np.sum(np.diff(obs.indptr)==1)),
                groups_with_real_choices=dict(train=int((~held).sum()),later=int(held.sum())),mean_full_menu_bhattacharyya=[float(stat[use,0].mean()) for use in [~held,held]],mean_absolute_log_difference_expected_exposure=[float(np.abs(stat[use,1]).mean()) for use in [~held,held]],unique_buyers=int(ids[:,:2].size),training_before=CUTOFF)
    (HERE/'pairs.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)

if __name__=='__main__':main()
