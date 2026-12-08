"""Direct, unfitted assignment test using historical stable attributes of the exact IDs."""
from pathlib import Path
import json
import numpy as np
from ..supervised_item_identity.trajectory_choice.data import load
from ..sequential_transducer.data import ROOT as STAGE
from ..supervised_item_identity.dataset import CACHE

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-historical-item-attributes')
CUTOFF=1789603200
CATS=64
FIELDS=[1,3,4]
ARMS=('personal','other_buyer','category')
RNG=50731


def read(p,k):
    return np.load(p/(k+'.npy'),mmap_mode='r')


def staged(name,chosen=None):
    z=load(name)
    if chosen is None:chosen=np.arange(len(z['uid']))
    return {k:z[k][chosen] for k in ('uid','feed_key','hlen','history_id','history_cat')}


def donor_profiles():
    z=load('early-same')
    rng=np.random.default_rng(RNG)
    selected=rng.choice(len(z['uid']),20000,replace=False)
    assert len(np.unique(z['uid'][selected]))==len(selected)
    return staged('early-same',selected)


def source(bank_controls):
    if (WORK/'attributes.npz').is_file():return
    sources=sorted((STAGE/'train').glob('[0-9][0-9][0-9]'));assert len(sources)==512
    evals=[load(t) for t in ('late-same','late-same-near','val')]
    # Filter after the fact only to reduce storage. Per-exact-ID means do not involve any other key.
    wanted=np.unique(np.concatenate([np.unique(bank_controls['history_id'])]+[
        np.unique(x) for z in evals for x in (z['item'],z['history_id'])]))
    wanted=wanted[wanted>0]
    mapper=np.full(int(wanted[-1])+1,-1,'i4');mapper[wanted]=np.arange(len(wanted),dtype='i4')
    banned=np.unique(np.r_[bank_controls['uid'],load('val')['uid'],load('test')['uid'],*[z['uid'] for z in evals[:-1]]])
    uid,ts,fd=[np.concatenate([read(p,k) for p in sources]) for k in ('uid','timestamp','feed')]
    use=(uid>0)&(ts<CUTOFF)&~np.isin(uid,banned)
    ix=np.flatnonzero(use);order=np.lexsort((fd[ix],-ts[ix],uid[ix]))
    eligible=np.sort(fd[ix[order[np.r_[True,np.diff(uid[ix][order])!=0]]]])
    assert not np.intersect1d(uid[np.isin(fd,eligible)],banned).size
    vote=np.zeros(len(wanted),'i4');sums=np.zeros((len(wanted),len(FIELDS)),'f8')
    for folder in sources:
        feeds=read(folder,'feed');ii=read(folder,'iid');offset=read(folder,'offset');chosen=np.flatnonzero(np.isin(feeds,eligible,assume_unique=True))
        n=read(folder,'size')[chosen];loc=np.repeat(offset[chosen]-np.r_[0,n.cumsum()[:-1]],n)+np.arange(n.sum())
        iid=ii[loc];q=mapper[iid.clip(0,len(mapper)-1)];mask=(iid>0)&(iid<len(mapper))&(q>=0)
        loc=loc[mask];q=q[mask]
        # Multiple occurrences in one slate do not count as separate buyer witnesses.
        g=np.repeat(np.arange(len(n),dtype='i4'),n)[mask]
        uniqueness=(g.astype('u8')<<np.uint64(32))|q.astype('u8')
        _,uj=np.unique(uniqueness,return_index=True);loc=loc[uj];q=q[uj]
        keys,inverse,counts=np.unique(q,return_inverse=True,return_counts=True)
        x=read(folder,'x')[loc][:,FIELDS]
        vote[keys]+=counts
        for j in range(len(FIELDS)):sums[keys,j]+=np.bincount(inverse,weights=x[:,j],minlength=len(keys))
    ok=vote>=2
    np.savez(WORK/'attributes.npz',ids=wanted[ok],attr=(sums[ok]/vote[ok,None]).astype('f4'),degree=vote[ok],donors=len(eligible),full_date_bound=CUTOFF)


def lookup(ids,keys):
    i=np.searchsorted(ids,keys).clip(max=len(ids)-1)
    return i,(ids[i]==keys)&(keys>0)


def profiles(history,ids,attr):
    n=len(history['uid']);hu=np.zeros((n,CATS,3),'f4');counts=np.zeros((n,CATS),'i2')
    for start in range(0,n,1024):
        sl=slice(start,start+1024);h=history['history_id'][sl];cat=history['history_cat'][sl]
        age=np.broadcast_to(np.arange(128),h.shape);s=np.argsort(h,axis=1,kind='stable')
        h=np.take_along_axis(h,s,axis=1);cat=np.take_along_axis(cat,s,axis=1);age=np.take_along_axis(age,s,axis=1)
        ix,ok=lookup(ids,h);valid=ok&np.c_[np.ones(len(h),bool),h[:,1:]!=h[:,:-1]]&(cat>=0)&(cat<CATS)
        row=np.broadcast_to(np.arange(len(h))[:,None],h.shape);cell=(row*CATS+cat)[valid]
        w=np.exp2(-age[valid]/32);hval=attr[ix[valid]];count=np.bincount(cell,minlength=len(h)*CATS)
        wsum=np.bincount(cell,weights=w,minlength=len(h)*CATS).clip(1e-8)
        mu=np.stack([np.bincount(cell,weights=w*hval[:,j],minlength=len(h)*CATS)/wsum for j in range(3)],axis=1)
        hu[sl]=mu.reshape(len(h),CATS,3);counts[sl]=count.reshape(len(h),CATS)
    return hu,counts


def bins(count):return np.digitize(count,[3,5,9,17])
def hbins(length):return np.digitize(length,[32,64,96,128])


def controls(history,counts,early,ecount,emu):
    row,cat=np.where(ecount>=2);key=(cat*5+bins(ecount[row,cat]))*5+hbins(early['hlen'][row])
    query=np.full(counts.shape,-1,'i4');prior=np.zeros((CATS,3),'f4')
    for c in np.unique(cat):prior[c]=emu[row[cat==c],c].mean(0)
    rr,cc=np.where(counts>=2);k=(cc*5+bins(counts[rr,cc]))*5+hbins(history['hlen'][rr])
    for cell in np.unique(k):
        ii=np.flatnonzero(k==cell);source=row[key==cell]
        if not len(source):continue
        seed=(history['feed_key'][rr[ii]].astype('u8')<<32)|cc[ii].astype('u8')
        seed=(seed^(seed>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
        chosen=source[(seed%len(source)).astype('i4')]
        assert not np.any(history['uid'][rr[ii]]==early['uid'][chosen])
        query[rr[ii],cc[ii]]=chosen
    return query,prior


def compute(tag,early,ecount,emu,ids,attr):
    z=load(tag);hist=staged(tag);mu,count=profiles(hist,ids,attr);ctrl,group=controls(hist,count,early,ecount,emu)
    row=z['ctx'];cat=z['cat'];ix,known=lookup(ids,z['item'])
    can=known&(count[row,cat]>=2)&(ctrl[row,cat]>=0)
    vals=np.zeros((len(row),3,3),'f4')
    # Fix equal weight in the published [0,1] scales. No labels fit any coefficient.
    for a,means in enumerate((mu[row,cat],emu[ctrl[row,cat].clip(0),cat],group[cat])):
        err=np.abs(attr[ix]-means);vals[:,a,0]=-err[:,1:].mean(1);vals[:,a,1]=-err[:,0];vals[:,a,2]=-err.mean(1)
    if tag!='val':
        cover=can.reshape(-1,4).all(1);v=vals.reshape(-1,4,3,3)
        contrast=v[:,0]-v[:,1]+v[:,2]-v[:,3];aa=contrast[cover]
        return dict(quartets=len(cover),fully_paired=int(cover.sum()),eligible_fraction=float(cover.mean()),
                    accuracy_half_tie={k:np.mean((aa[:,j]>1e-7)+.5*(np.abs(aa[:,j])<=1e-7),axis=0).tolist() for j,k in enumerate(ARMS)})
    np.savez(WORK/'val-signals.npz',covered=can,category=cat,personal=vals[:,0,0],other=vals[:,1,0],prior=vals[:,2,0])
    from ..sequential_transducer.context_readout.fit import make_baseline
    from ..target_guided_updates.evaluate import FIT_END,TUNE_END
    d,_,_,_=make_baseline()
    np.testing.assert_array_equal(d['f'],z['feed']);np.testing.assert_array_equal(d['i'],z['item'])
    out={};t=d['t'];y=d['y']
    for name,w in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        m=w&can;f=z['feed'][m];c=cat[m];yy=y[m];v=vals[m];order=np.lexsort((c,f));f=f[order];c=c[order];yy=yy[order];v=v[order]
        cuts=np.r_[0,1+np.flatnonzero((f[:-1]!=f[1:])|(c[:-1]!=c[1:])),len(f)]
        totals={};ng=0
        for a,b in zip(cuts[:-1],cuts[1:]):
            yes=yy[a:b]>0
            if not yes.any() or yes.all():continue
            ng+=1;num=int(yes.sum()*(~yes).sum())
            left=v[a:b][yes];right=v[a:b][~yes]
            delta=left[:,None]-right
            wins=((delta>1e-7)+.5*(np.abs(delta)<=1e-7)).sum(axis=(0,1))
            if int(f[a]) not in totals:totals[int(f[a])]=[0,np.zeros((3,3))]
            totals[int(f[a])][0]+=num;totals[int(f[a])][1]+=wins
        avg=np.mean([wins/comp for comp,wins in totals.values()],axis=0)
        out[name]=dict(candidates=int(w.sum()),supported_candidates=int(m.sum()),positives=int(y[w].sum()),supported_positives=int(y[m].sum()),feeds_with_pairs=len(totals),category_groups_with_pairs=ng,
                       pair_accuracy_equal_feed_weight={k:avg[j].tolist() for j,k in enumerate(ARMS)})
    return out


def main():
    WORK.mkdir(exist_ok=True);early=donor_profiles();source(early)
    with np.load(WORK/'attributes.npz') as z:ids=z['ids'];attr=z['attr'];nd=int(z['donors'])
    emu,ecount=profiles(early,ids,attr)
    result={tag:compute(tag,early,ecount,emu,ids,attr) for tag in ('late-same','late-same-near','val')}
    data=dict(anchors_with_two_distinct_buyers=len(ids),source_buyers=nd,cutoff_exclusive=CUTOFF,earlier_control_buyers=len(emu),
              score_columns=['f4_f5','f2_only','f2_f4_f5'],primary='f4_f5',results=result)
    (HERE/'profile.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(data,flush=True)


if __name__=='__main__':main()
