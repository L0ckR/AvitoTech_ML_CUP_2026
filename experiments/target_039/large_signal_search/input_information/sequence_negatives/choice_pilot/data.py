"""Choose cases by observed production outcomes; score from the earlier snapshot only."""
import json
from pathlib import Path
import numpy as np
from ..stage import CUT,WORK as SOURCE
from ..assess import pre_cut_buyers,hash64
from ....sequential_transducer.data import Shard,parts,vectors

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-sequence-choice-pilot')
ARCHIVE=Path('/tmp/avito-metric-policy/data.npz')
PC=24
PROJECTION=np.linalg.qr(np.random.default_rng(17421).standard_normal((128,PC)))[0].astype('f4')
NSTATIC=10+PC
NPERSON=1+PC+4*3*2+2
NF=NSTATIC+NPERSON


def write(name,obj):
    (HERE/(name+'.json')).write_text(json.dumps(obj,indent=2)+'\n')


def cases(near=True,fit_only=False):
    rows=np.memmap(SOURCE/'paired.bin',dtype='<i4',mode='r').reshape(-1,18)
    if near:rows=rows[rows[:,17]==1]
    starts=np.r_[0,1+np.flatnonzero(np.any(rows[1:,[1,5]]!=rows[:-1,[1,5]],axis=1))]
    ends=np.r_[starts[1:],len(rows)]
    group=rows[starts]
    earlyusers=pre_cut_buyers()
    menu=np.memmap(SOURCE/'confirmed-menus.bin',dtype='<i4',mode='r').reshape(-1,23)
    def keys(a,b):return a.astype('i8')*2**32+b
    mkey=keys(menu[:,1],menu[:,10]);order=np.argsort(mkey);mkey=mkey[order]
    assert np.all(mkey[1:]!=mkey[:-1])
    official=np.unique(np.concatenate([Shard(split,p).uid for split in ['val','test'] for p in parts(split)]))
    output={}
    for tag,scope in [('fit',group[:,4]<CUT),('hold',(group[:,3]>=CUT)&~np.isin(group[:,0],earlyusers))]:
        if fit_only and tag=='hold':continue
        ids=np.flatnonzero(scope&(ends-starts>=3))
        # hash of the original menu and the observed chosen item, no use of future fields
        h=hash64(keys(group[ids,1],group[ids,5]).astype('u8'))
        pick=ids[np.lexsort((h,group[ids,0]))]
        pick=pick[np.r_[True,np.diff(group[pick,0])!=0]]
        head=group[pick];ix=keys(head[:,1],head[:,5])
        locate=np.searchsorted(mkey,ix);np.testing.assert_array_equal(mkey[locate],ix)
        selected=menu[order[locate]]
        assert not np.intersect1d(head[:,0],official[official>0]).size
        out={k:np.zeros((len(pick),4),'i4') for k in ['items','positions']}
        for row,e in enumerate(pick):
            options=rows[starts[e]:ends[e]]
            ids3=np.lexsort((options[:,6],abs(options[:,10]-options[:,11])))[:3]
            out['items'][row]=np.r_[head[row,5],options[ids3,6]]
            out['positions'][row]=np.r_[head[row,10],options[ids3,11]]
        out.update(uid=head[:,0],feed=head[:,1],old_t=head[:,3],new_t=head[:,4],cat=head[:,9],
                   shard=selected[:,3],local=selected[:,4],true_slot=selected[:,11])
        output[tag]=out
    if not fit_only:assert len(np.intersect1d(output['fit']['uid'],output['hold']['uid']))==0
    return output


def normalize(x):
    x=np.asarray(x,'f4')
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.)


def get_features(sh,g,idx,bank,history=None):
    # idx is relative to the original slate. No geometry of the sampled quadruple.
    offset=int(sh.offset[g]);n=int(sh.size[g]);ii=sh.idx[offset+idx]
    item=normalize(bank[ii.clip(0)]);item[ii<0]=0
    past,pg=(sh,g) if history is None else history
    user=normalize(past.user[pg]); proj=item@PROJECTION
    static=np.column_stack([sh.x[offset+idx],sh.rank2[offset+idx].astype('f4')/(2*n),proj*np.sqrt(128)])
    h=int(past.hlen[pg]);hist=past.hidx[pg,:h];ht=past.htype[pg,:h];hc=past.hcat[pg,:h]; cc=sh.cat[offset+idx]
    histvec=normalize(bank[hist.clip(0)]);histvec[hist<0]=0
    sim=item@histvec.T
    col=[(item@user)[:,None],proj*(user@PROJECTION)*128]
    valid=(hist>=0)&np.any(histvec,axis=1)
    for left,right in [(0,8),(8,32),(32,128)]:
        inds=(np.arange(h)>=left)&(np.arange(h)<right)&valid
        same=(cc[:,None]==hc[None,:])
        strong=np.isin(ht,[2,3,5,6,8,9,10])
        for mask in [np.broadcast_to(inds,sim.shape),same&inds,inds&strong&same,inds&~strong&same]:
            count=mask.sum(1)
            avg=(sim*mask).sum(1)/np.maximum(count,1)
            best=np.where(mask,sim,-2).max(axis=1,initial=-2)
            col.extend((np.where(count,best,0)[:,None],avg[:,None]))
    col.extend((np.mean(cc[:,None]==hc,axis=1)[:,None] if h else np.zeros((len(idx),1)),np.full((len(idx),1),h/128.)))
    X=np.column_stack([static,*col]).astype('f4')
    assert X.shape==(len(idx),NF) and np.isfinite(X).all()
    return X,item,cc


def source(near=True,work=WORK,fit_only=False):
    work.mkdir(exist_ok=True)
    choose=cases(near,fit_only);bank=vectors('train')
    info={}
    for tag,d in choose.items():
        M=len(d['uid'])
        X=np.empty((M,4,NF),'f4');size=np.empty(M,'i2')
        for p in np.unique(d['shard']):
            sh=Shard('train',int(p))
            for row in np.flatnonzero(d['shard']==p):
                g=int(d['local'][row]);assert sh.feed[g]==d['feed'][row] and sh.uid[g]==d['uid'][row] and sh.timestamp[g]==d['old_t'][row]
                sl=slice(sh.offset[g],sh.offset[g+1]);cand=sh.iid[sl];where=np.flatnonzero(np.isin(cand,d['items'][row]))
                assert len(where)==4
                loc=where[np.argsort(cand[where])][np.searchsorted(np.sort(cand[where]),d['items'][row])]
                np.testing.assert_array_equal(sh.iid[sl][loc],d['items'][row]);np.testing.assert_array_equal(sh.pos[sl][loc],d['positions'][row])
                np.testing.assert_array_equal(sh.target[sl][loc],[1,0,0,0])
                x,item,cc=get_features(sh,g,loc,bank)
                assert loc[0]==d['true_slot'][row] and np.all(cc==d['cat'][row]) and (not near or np.all((item[1:]@item[0])>=.85-2e-6))
                X[row]=x;size[row]=sh.size[g]
        np.savez(work/f'{tag}.npz',**d,X=X,size=size)
        info[tag]={'cases':M,'unique_buyers':len(np.unique(d['uid'])),'gap_1h':int(np.sum(d['new_t']-d['old_t']<=3600)),
                   'gap_24h':int(np.sum(d['new_t']-d['old_t']<=86400)),'new_t_min':int(d['new_t'].min()),'new_t_max':int(d['new_t'].max())}
        print(tag,info[tag],flush=True)
    if work==WORK:write('source',info)
    return info


if __name__=='__main__':source()
