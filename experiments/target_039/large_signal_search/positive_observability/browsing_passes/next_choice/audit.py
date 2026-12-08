"""Independent risk-set and scalar marginalization checks."""
import numpy as np
from .data import ARCHIVE,WORK,NA,NO,Shard,parts,vectors,candidate,relations,save

def main():
    rng=np.random.default_rng(701529)
    roster=np.load(WORK/'roster.npy');off=np.load(WORK/'offset.npy');yy=np.load(WORK/'label.npy')
    rr=np.load(WORK/'real.npy',mmap_mode='r');ss=np.load(WORK/'sham.npy',mmap_mode='r')
    bank=vectors('train');diff=[];same=[]
    for j in rng.choice(len(roster),48,replace=False):
        p,g,feed,uid,a,b,sham,split,n,posgap,gap,strict=roster[j]
        sh=Shard('train',p);slots=np.arange(sh.size[g]);rows=sh.offset[g]+slots;mask=slots!=a
        assert sh.feed[g]==feed and sh.uid[g]==uid and len(slots)==n+1 and len({a,b,sham})==3
        assert sh.target[rows[a]]==sh.target[rows[b]]==1 and sh.pos[rows[a]]<sh.pos[rows[b]]
        assert sh.cat[rows[a]]==sh.cat[rows[sham]] and abs(sh.pos[rows[sham]]-sh.pos[rows[a]])<=10
        assert np.array_equal(yy[off[j]:off[j+1]],(slots[mask]==b))
        c=candidate(sh,g,slots,bank)
        sim=(c['u']@c['u'][a]).clip(-1,1);false_sim=(c['u']@c['u'][sham]).clip(-1,1)
        false_sim[sham]=sim[sham]
        diff.append(max(np.max(abs(rr[off[j]:off[j+1],0]-sim[mask])),
                        np.max(abs(ss[off[j]:off[j+1],0]-false_sim[mask]))))
        same.append(int(sh.cat[rows[a]]==sh.cat[rows[b]]))
    v=np.load(ARCHIVE);z=np.load(WORK/'val.npz');model=np.load(WORK/'model.npz');bank=vectors('val')
    seg=v['off'];ids,base,feed=(v[k] for k in ('i','b','f'));feeds=feed[seg[:-1]]
    sample=set(rng.choice(len(feeds),32,replace=False));err=[];rowcount=0;mask_y=0
    for p in parts('val'):
        sh=Shard('val',p)
        for g,kk in enumerate(sh.feed):
            j=int(np.searchsorted(feeds,kk))
            if j not in sample:continue
            rows=np.arange(seg[j],seg[j+1]);slots=np.argsort(sh.iid[sh.offset[g]:sh.offset[g+1]],kind='stable')
            c=candidate(sh,g,slots,bank);b=base[rows].astype('f8');n=len(rows)
            if n<2:continue
            actual=ids[rows];a=np.lexsort((actual,-b))[:16]
            w=np.exp(b[a]-b.max());w/=w.sum();q=np.exp(b-b.max());q/=q.sum()
            raw=relations(c,a);u=model['real_coef'][NA+NO:];m=model['real_center'][NA+NO:];s=model['real_scale'][NA+NO:]
            h=np.einsum('aif,f->ai',np.clip((raw-m)/s,-6,6),u)
            den=np.empty(len(a));h=np.exp(h.astype('f8'))
            for k,anchor in enumerate(a):
                den[k]=sum(float(q[l])*float(h[k,l]) for l in range(n) if l!=anchor)
            pred=np.empty(n)
            for l in range(n):
                support=[k for k,anchor in enumerate(a) if l!=anchor]
                new=sum(w[k]*h[k,l]/den[k] for k in support)
                old=sum(w[k]/(1-q[a[k]]) for k in support)
                pred[l]=np.log(new/old)
            err.append(np.max(np.abs(pred-z['unknown_real'][rows])));rowcount+=n
            if z['valid'][j]:
                seed=int(z['seed'][j]);assert seed in rows and v['y'][seed]==1;mask_y+=1
    assert max(err)<1e-5 and max(diff)<1e-5
    save('audit',dict(raw_source_menus=len(diff),max_conditional_cosine_error=float(max(diff)),
        validation_menus=len(err),validation_rows=rowcount,valid_revealed_positives_checked=mask_y,
        max_scalar_marginalization_error=float(max(err))))

if __name__=='__main__':main()
