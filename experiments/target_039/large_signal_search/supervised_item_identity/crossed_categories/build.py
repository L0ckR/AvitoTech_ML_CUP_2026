"""Recover oppositely chosen exact competing listings from different categories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ..crossed_menus import CUTOFF, FIELDS, WORK as PARENT, match, read, seen_buyers, counts
from ...sequential_transducer.data import Shard, vectors

WORK = PARENT/'crossed-categories'
HERE = Path(__file__).resolve().parent


def use_feeds(t, uid, blocked, earlier):
    return ((t<CUTOFF) if earlier else (t>=CUTOFF)) & ~np.isin(uid,blocked)


def admissible(pos, offset, size, item):
    end = np.repeat(np.maximum.reduceat(pos,offset[:-1]),size)
    return (pos>0) & (pos<end) & ((end>=30)|(pos!=end-2)) & (item>0)


def positive_ids(blocked, earlier):
    ids=[]; maxid=0
    for k in range(512):
        t,u,y,p,off,n,i=[read('train',k,z) for z in ('timestamp','uid','target','pos','offset','size','iid')]
        active=use_feeds(t,u,blocked,earlier)
        keep=(y>0) & np.repeat(active,n) & admissible(p,off,n,i)
        ids.append(i[keep]);maxid=max(maxid,int(i.max()))
    seen=np.zeros(maxid+1,dtype=bool); seen[np.concatenate(ids)]=True
    return seen


def enumerate_menus(blocked, earlier):
    seen=positive_ids(blocked,earlier)
    result={k:[] for k in FIELDS};info={'eligible_feeds':0,'eligible_candidates':0,'eligible_positives':0,'cross_category_pairs_all':0,'cross_category_pairs_with_close_positions':0}
    for k in range(512):
        time, uid, size, offset, feed = [read('train',k,z) for z in ('timestamp','uid','size','offset','feed')]
        use=use_feeds(time,uid,blocked,earlier)
        if not use.any(): continue
        iid,target,cat,pos = [read('train',k,z) for z in ('iid','target','cat','pos')]
        valid=admissible(pos,offset,size,iid)
        win=np.flatnonzero((target>0) & valid & np.repeat(use,size));group=np.searchsorted(offset[1:],win,side='right')
        info['eligible_feeds']+=int(use.sum());info['eligible_candidates']+=int(size[use].sum());info['eligible_positives']+=len(win)
        neg=(target==0)&valid; possible=neg&seen[iid.clip(0)]
        for j in range(0,len(win),2048):
            p=win[j:j+2048];ctx=group[j:j+2048];slot=np.arange(size[ctx].max())[None,:]
            ix=np.minimum(offset[ctx,None]+slot,len(iid)-1)
            opportunity=(slot<size[ctx,None]) & neg[ix] & (cat[p,None]!=cat[ix]) & (iid[p,None]!=iid[ix]) & (pos[p,None]!=pos[ix])
            info['cross_category_pairs_all']+=int(opportunity.sum())
            info['cross_category_pairs_with_close_positions']+=int((opportunity & (np.abs(pos[p,None]-pos[ix])<=10)).sum())
            r,cols=np.nonzero(opportunity & possible[ix]);n=ix[r,cols];a=p[r];owner=ctx[r]
            lo=np.minimum(iid[a],iid[n]);hi=np.maximum(iid[a],iid[n]);low=iid[a]==lo
            result['key'].append((lo.astype('u8')<<np.uint64(32))|hi.astype('u8'))
            result['low_won'].append(low);result['uid'].append(uid[owner]);result['feed'].append(feed[owner]);result['gap'].append(np.where(low,pos[n]-pos[a],pos[a]-pos[n]).astype('i2'))
    x={k:np.concatenate(arr) for k,arr in result.items()};info['encounters_after_necessary_filter']=len(x['key']);info['different_positive_ids']=int(seen.sum())
    return x,info


def catalog_keys(feed,item):
    return (feed.astype('u8')<<np.uint64(32))|item.astype('u8')


def gather(rosters):
    targets={};all_keys=[]
    for tag,rows in rosters.items():
        f=rows[:,[2,2,3,3]];i=rows[:,[0,1,1,0]];keys=catalog_keys(f,i)
        targets[tag]=keys;all_keys.append(keys.ravel())
    request=np.unique(np.concatenate(all_keys));feeds=np.unique((request>>np.uint64(32)).astype('i4'))
    total=len(request);output={k:np.empty(total,dt) for k,dt in {'idx':'i4','target':'i1','cat':'i1','time':'i4','uid':'i4','pos':'i2','size':'i2'}.items()}
    users=np.empty((total,128),'i1');raw=np.empty((total,5),'f4');rank=np.empty_like(raw);written=np.zeros(total,bool);bank=vectors('train')
    for k in range(512):
        ff=read('train',k,'feed');sel=np.flatnonzero(np.isin(ff,feeds))
        if not len(sel):continue
        d=Shard('train',k);ns=d.size[sel];who=np.repeat(sel,ns);rows=np.repeat(d.offset[sel]-np.r_[0,np.cumsum(ns,dtype='i8')[:-1]],ns)+np.arange(len(who))
        keys=catalog_keys(d.feed[who],d.iid[rows]);where=np.minimum(np.searchsorted(request,keys),len(request)-1);use=request[where]==keys
        dest=where[use];r=rows[use];g=who[use];assert not written[dest].any() and len(np.unique(dest))==len(dest);written[dest]=True
        for name in ('idx','target','cat','pos'):output[name][dest]=getattr(d,name)[r]
        for name,src in (('time',d.timestamp),('uid',d.uid),('size',d.size)):output[name][dest]=src[g]
        users[dest]=d.user[g];raw[dest]=d.x[r];rank[dest]=d.rank2[r]/(2*d.size[g,None].astype('f4'))
    assert written.all()
    data={}
    for tag,keys in targets.items():
        row=rosters[tag];ix=np.searchsorted(request,keys);arrays={k:v[ix] for k,v in output.items()}
        # The requirement applies to each appearance. Category switches of the same ID would be ambiguous.
        cat=arrays['cat']; consistent=(cat[:,0]==cat[:,3])&(cat[:,1]==cat[:,2]);n_changed=int((~consistent).sum())
        arrays={k:v[consistent] for k,v in arrays.items()};cat=cat[consistent];row=row[consistent];ix=ix[consistent]
        assert (cat[:,0]!=cat[:,1]).all() and (arrays['target']==[1,0,1,0]).all()
        p=arrays['pos'].astype('i4');assert ((p[:,1]-p[:,0])*(p[:,2]-p[:,3])>0).all()
        if tag=='near':assert max(np.abs(p[:,1]-p[:,0]).max(initial=0),np.abs(p[:,2]-p[:,3]).max(initial=0))<=10
        assert np.array_equal(arrays['uid'],row[:,[4,4,5,5]]) and len(np.unique(row[:,4:]))==2*len(row)
        arrays['time']=arrays['time'][:,::2];arrays['uid']=arrays['uid'][:,::2]
        user=users[ix[:,::2]];item_vec=np.array(bank[arrays['idx'].clip(0)]);item_vec[arrays['idx']<0]=0
        cos=np.empty((len(ix),4),'f4');valid=np.zeros((len(ix),4),bool)
        for j in range(0,len(ix),4096):
            sl=slice(j,j+4096);u=np.repeat(user[sl].astype('f8'),2,axis=1);v=item_vec[sl].astype('f8');norm=np.linalg.norm(u,axis=2)*np.linalg.norm(v,axis=2)
            cos[sl]=(u*v).sum(2)/norm.clip(1.);valid[sl]=norm>0
        arrays.update(roster=row,x=raw[ix],rank=rank[ix],users=user,vectors=item_vec,cos=cos,valid=valid,item=row[:,[0,1,1,0]])
        data[tag]=(arrays,n_changed)
    return data


def atomic_json(path,info):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(info,indent=2)+'\n');tmp.replace(path)


def main(early):
    WORK.mkdir(exist_ok=True,parents=True);prefix='early' if early else 'late'
    past,banned=seen_buyers();blocked=np.unique(np.r_[0,banned] if early else np.r_[0,banned,past]);x,info=enumerate_menus(blocked,early)
    print(prefix,'enumerated',info,flush=True);sets={};info['tables']={}
    for tag,nearby in [('near',True),('all',False)]:
        sets[tag],meta=match(x,nearby=nearby,same_order=True)
        info['tables'][tag]=meta;print(prefix,tag,meta,flush=True)
        np.save(WORK/f'{prefix}-{tag}-preliminary-roster.npy',sets[tag])
    del x
    info.update(cutoff=CUTOFF,known_earlier_train_buyers=len(past),excluded_known_valtest_buyers=len(banned))
    atomic_json(WORK/f'{prefix}-inventory.json',info)
    publish(prefix,sets,info)


def publish(prefix,sets,info):
    for tag,(arrays,moved) in gather(sets).items():
        final=WORK/f'{prefix}-{tag}.npz';tmp=WORK/f'{prefix}-{tag}.partial.npz';np.savez(tmp,**arrays);tmp.replace(final)
        c=arrays['cos'].astype('f8');cs=c[:,0]-c[:,1]+c[:,2]-c[:,3];v=arrays['valid'].all(1);d=arrays['x'];contrast=(d[:,0]-d[:,1])+(d[:,2]-d[:,3]);valid_x=np.isfinite(contrast)
        stat=info['tables'][tag];stat.update(final_rows=len(cs),rejected_category_changes=moved,finite_contrast_frequency=valid_x.mean(0).tolist() if len(cs) else None,raw_nonzero_frequency=np.mean(np.where(valid_x,contrast,0)!=0,axis=0).tolist() if len(cs) else None,raw_assignment_rms=np.sqrt(np.nanmean(contrast.astype('f8')**2,axis=0)).tolist() if len(cs) else None,cosine=counts(cs),all_vectors_present=int(v.sum()),cosine_complete=counts(cs[v]),output_sha256=hashlib.sha256(final.read_bytes()).hexdigest())
        print(prefix,tag,'available',len(cs),final,flush=True)
    atomic_json(HERE/f'{prefix}.json',info)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--period',required=True,choices=('early','late'));a=ap.parse_args();main(a.period=='early')
