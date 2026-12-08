"""Inductive pair-outcome residual retrieval with exact buyer-held folds and matched-label permutation."""
import ctypes
import subprocess
import numpy as np
from scipy.special import expit,logit

from .data import HERE,WORK,ARCHIVE,write,hash64


def unit(x):
    return x/np.maximum(1e-8,np.linalg.norm(x,axis=1,keepdims=True))


def project(state,pairs,trainpairs,q):
    all_rows=np.r_[pairs['left'][trainpairs],pairs['right'][trainpairs]]
    sample=all_rows[::max(1,len(all_rows)//40000)]
    lo=pairs['left'][q];hi=pairs['right'][q];vectors=[];locations=[]
    for s in (0,128):
        a=np.array(state[sample,s:s+128],dtype='f8');center=a.mean(0);a-=center
        eigen,matrix=np.linalg.eigh((a.T@a)/len(a));chosen=np.arange(127,111,-1)
        rotation=(matrix[:,chosen]/np.maximum(eigen[chosen],1e-7)**.25).astype('f4')
        center=center.astype('f4');diff=np.empty((len(lo),16),'f4');mid=np.empty((len(lo),6),'f4')
        for i in range(0,len(lo),18000):
            sl=slice(i,i+18000)
            l=(state[lo[sl],s:s+128]-center)@rotation;r=(state[hi[sl],s:s+128]-center)@rotation
            diff[sl]=unit(l-r);mid[sl]=unit((l+r)[:,:6])
        vectors.append(diff);locations.append(mid)
    directions=unit(np.column_stack(vectors))
    mids=unit(np.column_stack(locations))
    return directions,mids


def permute(y,uid,bucket,delta,mid,gap):
    # Retain local success rates by difficulty, incumbent direction, latent orientation
    # and broad setting, then reassign outcomes between unrelated comparisons.
    # A cluster with only one buyer stays unchanged.
    cell=np.column_stack((bucket,(delta[:,0]>0),(delta[:,16]>0),(mid[:,0]>0),np.digitize(gap,[.04,.18])))
    order=np.lexsort(cell.T[::-1]);cuts=np.r_[0,1+np.flatnonzero(np.any(cell[order[1:]]!=cell[order[:-1]],axis=1)),len(order)]
    rng=np.random.default_rng(194337);sh=y.copy();changed=0;movable=0
    for a,b in zip(cuts[:-1],cuts[1:]):
        ind=order[a:b];u=uid[ind]
        if len(np.unique(u))<2:continue
        # Sorting buyer blocks, then circularly rotating by the largest buyer count,
        # avoids same-buyer assignments whenever the largest block is at most half.
        rr=ind[np.lexsort((rng.random(len(ind)),u))];nu=np.unique(u,return_counts=True)[1]
        jump=nu.max()
        if 2*jump>len(rr):continue
        move=np.roll(rr,int(rng.integers(jump,len(rr)-jump+1)))
        assert (uid[rr]!=uid[move]).all()
        sh[rr]=y[move];movable+=len(rr)
    return sh,dict(rows=len(y),permutable=movable,changed_outcomes=int((sh!=y).sum()))


def ride(d,p,state,train,queries,fn):
    L,R,G=p['left'],p['right'],p['g'];y=d['y'];base=d['b'];uid=p['uid'][G]
    bank=train[G]&(y[L]!=y[R])
    tr=np.flatnonzero(bank);qe=np.flatnonzero(queries[G]&(uid>0))
    assert not np.intersect1d(uid[tr],uid[qe]).size
    full=np.r_[tr,qe];n=len(tr);dirs,mid=project(state,p,np.flatnonzero(train[G]),full)
    gap=base[L[full]]-base[R[full]];bucket=p['bucket'][full];yl=y[L[tr]].astype('f8');ud=uid[tr]
    sham,stat=permute(yl,ud,bucket[:n],dirs[:n],mid[:n],gap[:n])
    q2=np.zeros((len(qe),7),'f4')
    for cell in np.unique(bucket[n:]):
        known=np.flatnonzero(bucket[:n]==cell);get=np.flatnonzero(bucket[n:]==cell)
        if len(known)<8:continue
        da=dirs[known];ma=mid[known];bn=len(known)
        z=np.column_stack((np.tile(ma,(2,1))*np.float32(np.sqrt(.34)),
            np.r_[da,-da]*np.float32(np.sqrt(.66))))
        bk=tr[known]; leftcat=p['category'][L[bk]];rightcat=p['category'][R[bk]]
        ca=np.r_[leftcat,rightcat];cb=np.r_[rightcat,leftcat];users=np.tile(ud[known],2)
        yg=np.r_[yl[known],1-yl[known]];sg=np.r_[sham[known],1-sham[known]]
        sourcegap=np.r_[gap[known],-gap[known]];pp=expit(sourcegap.astype('f8'))
        base_mean=expit(gap[known].astype('f8')).mean()
        pr=(yl[known].sum()+16*base_mean)/(bn+16)
        direct=np.clip(logit(pr)-logit(base_mean),-1.5,1.5)
        choose=min(96,2*bn)
        for a in range(0,len(get),512):
            qj=get[a:a+512];qq=n+qj;rq=qe[qj]
            zz=np.column_stack((mid[qq]*np.float32(np.sqrt(.34)),dirs[qq]*np.float32(np.sqrt(.66))))
            sims=zz@z.T
            sims+=.08*(p['category'][L[rq],None]==ca[None,:]);sims+=.08*(p['category'][R[rq],None]==cb[None,:])
            sims-=.08*np.abs(gap[qq,None]-sourcegap[None,:]).clip(0,2)
            which=np.argpartition(sims,-choose,axis=1)[:,-choose:]
            ss=np.take_along_axis(sims,which,axis=1)
            o=np.lexsort((which,-ss),axis=1);which=np.ascontiguousarray(np.take_along_axis(which,o,axis=1),dtype='i4')
            ss=np.ascontiguousarray(np.take_along_axis(ss,o,axis=1),dtype='f4')
            dest=np.zeros((len(qj),6),'f4')
            fn(len(qj),choose,len(yg),*[v.ctypes.data for v in (which,ss,users,yg,sg,pp,dest)])
            q2[qj,:6]=dest;q2[qj,6]=np.where(dest[:,2]>=8,direct,0.)
    return qe,q2,stat


def main():
    d=dict(np.load(ARCHIVE));p=dict(np.load(WORK/'pairs.npz'));state=np.load(WORK/'states.npy',mmap_mode='r')
    so=WORK/'votes.so';subprocess.run(['g++','-O3','-march=native','-std=c++17','-shared','-fPIC',str(HERE/'votes.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));fn=lib.vote;fn.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*7;fn.restype=None
    result=np.zeros((len(p['g']),7),'f4');seen=np.zeros(len(result),bool);reports={}
    for fold in range(6):
        if fold==5:query=(d['cal']|d['early']|d['late']);fit=p['eligible']
        else:
            query=d['fit']&(p['fold']==fold)
            fit=p['eligible']&(p['fold']!=fold)
        ix,values,s=ride(d,p,state,fit,query,fn);assert not seen[ix].any();seen[ix]=True
        result[ix]=values;reports[str(fold)]=s;print('fold',fold,len(ix),s,flush=True)
    assert np.all(np.isfinite(result))
    np.save(WORK/'votes.npy',result);write('retrieval',reports)
if __name__=='__main__':main()
