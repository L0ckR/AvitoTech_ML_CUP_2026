"""Construct the actual choice set for a given observed anchor."""
from pathlib import Path
import json

import numpy as np
from ....input_information.sequence_negatives.assess import hash64, pre_cut_buyers
from ....input_information.sequence_negatives.choice_pilot.data import normalize, ARCHIVE
from ....sequential_transducer.data import Shard, vectors, parts
from ...data.stage import CUT
from ..data.pairs import WORK as SOURCE

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-browsing-next-choice')
NA, NO, NR = 18, 9, 19


def save(tag,data):
    (HERE/(tag+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')


def candidate(sh,g,slots,bank):
    idx=sh.offset[g]+slots
    ci=sh.idx[idx];u=normalize(bank[ci.clip(0)]);u[ci<0]=0
    cat=sh.cat[idx];x=sh.x[idx];pct=sh.rank2[idx].astype('f4')/(2*sh.size[g])
    user=u@normalize(sh.user[g])
    past=sh.hidx[g,:min(int(sh.hlen[g]),16)]
    good=past>=0
    if good.any():
        h=normalize(bank[past[good]])
        cosine=u@h.T;hc=sh.hcat[g,:len(past)][good]
        avg=cosine.mean(1);best=cosine.max(1);rec=cosine[:,0]
        share=np.mean(cat[:,None]==hc[None,:],axis=1)
    else: avg=best=rec=share=np.zeros(len(slots),'f4')
    common=np.column_stack((x,pct,(pct-.5)**2,user,avg,best)).astype('f4')
    assert common.shape[1]==NA
    return dict(u=u,cat=cat,pct=pct,user=user,avg=avg,share=share,static=common)


def relations(c,anchors,other=None,cosmat=None):
    # shape [anchors,candidates,features]; compute once per slate on CPU
    anchors=np.asarray(anchors)
    sim=c['u'][anchors]@c['u'].T if cosmat is None else cosmat[anchors]
    same=(c['cat'][anchors,None]==c['cat'][None,:]).astype('f4')
    diff=c['pct'][None,:,:]-c['pct'][anchors,None,:]
    u=c['user'][None,:];au=c['user'][anchors,None]
    hs=c['share'][None,:]
    shape=sim.shape
    x=np.concatenate((np.stack((sim,sim**2,np.maximum(sim-.5,0),np.maximum(sim-.8,0),same,same*sim,
                             sim*u,sim*au,same*u,same*hs),axis=2),
                      abs(diff),np.mean(diff**2,axis=2,keepdims=True),
                      (diff[:,:,0]*diff[:,:,2])[:,:,None], (diff[:,:,1]*diff[:,:,3])[:,:,None],
                      (sim*np.mean(abs(diff),axis=2))[:,:,None]),axis=2).astype('f4')
    assert x.shape==(*shape,NR)
    if other is not None:
        # Only the candidate equal to its own sham anchor needs another reference.
        other=np.asarray(other)
        orig=relations(c,other,cosmat=cosmat)
        x[np.arange(len(anchors)),anchors]=orig[np.arange(len(anchors)),anchors]
    return x


def position(pos,a,n):
    dp=pos-pos[a]
    return np.column_stack((pos/max(n,1),(pos/max(n,1))**2,pos==0,pos==1,pos==2,
        dp>0,np.exp(-abs(dp)/4),np.exp(-abs(dp)/20),(dp>0)*np.exp(-abs(dp)/8))).astype('f4')


def candidates():
    p=dict(np.load(SOURCE/'passes.npz'))
    take=p['raw_adjacent']&(p['split']>0)
    assert np.all(p['left_target'][take]==1) and np.all(p['right_target'][take]==1)
    assert np.all(p['left_event_slot'][take]-p['right_event_slot'][take]==1)
    assert np.all(p['left_position'][take]<p['right_position'][take])
    users=p['uid'];key=hash64((p['feed'].astype('u8')<<32)+p['right_item'].astype('u8')+11743)
    raw_counts={};select=[]
    for t in (1,2):
        ids=np.flatnonzero(take&(p['split']==t));by=ids[np.lexsort((key[ids],users[ids]))]
        by=by[np.r_[True,np.diff(users[by])!=0]];n=len(by)
        if t==1:by=by[np.argsort(hash64(users[by].astype('u8')+993201))[:24000]]
        raw_counts[str(t)]={'pairs':len(ids),'buyers':n,'inspected':len(by)}
        select.extend(by)
    ix=np.array(select)
    assert np.all(p['t0'][ix[p['split'][ix]==1]]+p['gap'][ix[p['split'][ix]==1]]<CUT)
    hold=ix[p['split'][ix]==2]
    assert np.all(p['t0'][hold]>=CUT) and not np.intersect1d(users[hold],pre_cut_buyers()).size
    assert not np.intersect1d(users[ix],np.concatenate([Shard(z,i).uid for z in ('val','test') for i in parts(z)])).size
    chosen=ix[np.lexsort((p['menu'][ix],p['part'][ix]))]
    return p,chosen,raw_counts


def source():
    p,chosen,counts=candidates();sh_idx=-1;roster=[]
    for ix in chosen:
        part=int(p['part'][ix]);g=int(p['menu'][ix]);a=int(p['left_slot'][ix]);b=int(p['right_slot'][ix])
        if part!=sh_idx:sh_idx=part;sh=Shard('train',part)
        rows=np.arange(sh.offset[g],sh.offset[g+1]);n=len(rows)
        cat=sh.cat[rows];pos=sh.pos[rows]
        assert sh.feed[g]==p['feed'][ix] and sh.iid[rows[a]]==p['left_item'][ix] and sh.iid[rows[b]]==p['right_item'][ix]
        assert np.all(sh.target[rows[[a,b]]]==1)
        eligible=np.flatnonzero((cat==cat[a])&(abs(pos-pos[a])<=10)&(rows!=rows[a])&(rows!=rows[b]))
        if not len(eligible):continue
        h=hash64(sh.iid[rows[eligible]].astype('u8')+np.uint64(sh.feed[g]))
        repl=eligible[np.lexsort((h,abs(pos[eligible]-pos[a])))[0]]
        roster.append((part,g,p['feed'][ix],p['uid'][ix],a,b,repl,p['split'][ix],n-1,abs(pos[a]-pos[repl]),p['gap'][ix],p['strict'][ix]))
    roster=np.asarray(roster,'i4');np.save(WORK/'roster.npy',roster);off=np.r_[0,roster[:,8].cumsum()]
    mem={}
    for name,nc in [('common',NA+NO),('real',NR),('sham',NR)]:
        mem[name]=np.lib.format.open_memmap(WORK/(name+'.npy'),mode='w+',shape=(int(off[-1]),nc),dtype='f4')
    labels=np.zeros(off[-1],'i1');sh_idx=-1;bank=vectors('train')
    for j,(part,g,_,_,a,b,repl,split,n,_,_,_) in enumerate(roster):
        if part!=sh_idx:sh_idx=part;sh=Shard('train',int(part))
        slots=np.arange(n+1);c=candidate(sh,g,slots,bank);sl=slice(off[j],off[j+1])
        keep=slots!=a;row=sh.offset[g]+slots
        mem['common'][sl]=np.c_[c['static'],position(sh.pos[row],a,n+1)][keep]
        r=relations(c,[a])[0];s=relations(c,[repl],[a])[0]
        mem['real'][sl]=r[keep];mem['sham'][sl]=s[keep];labels[sl]=(slots==b)[keep]
    for m in mem.values():m.flush()
    np.save(WORK/'label.npy',labels);np.save(WORK/'offset.npy',off)
    save('roster',dict(source=counts,accepted={str(k):{'menus':int(np.sum(roster[:,7]==k)),
        'alternatives':int(roster[roster[:,7]==k,8].sum()),'median_sham_position_gap':float(np.median(roster[roster[:,7]==k,9])),
        'strict_tail':int(roster[roster[:,7]==k,11].sum())} for k in (1,2)}))
    print('done source',len(roster),off[-1],flush=True)

if __name__=='__main__':
    WORK.mkdir(exist_ok=True);source()
