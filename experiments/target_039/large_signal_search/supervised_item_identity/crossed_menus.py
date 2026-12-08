"""Measure opposite choices of exactly the same two listings by two new train buyers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ..sequential_transducer.data import ROOT, vectors

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-supervised-item-identity')
CUTOFF = 1789689600
FIELDS = ('key', 'low_won', 'uid', 'feed', 'gap')


def read(split, part, name):
    return np.load(ROOT / split / f'{part:03d}' / (name + '.npy'), mmap_mode='r')


def mix(ids):
    x = np.array(ids, dtype='u8')
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xbf58476d1ce4e5b9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94d049bb133111eb)
    return x ^ (x >> np.uint64(31))


def seen_buyers():
    early = np.unique(np.concatenate([read('train', k, 'uid')[read('train', k, 'timestamp') < CUTOFF]
                                      for k in range(512)]))
    banned = np.unique(np.concatenate([read(s, k, 'uid') for s in ('val','test') for k in range(64)]))
    return early[early > 0], banned[banned > 0]


def menu_blocks(blocked, earlier=False, near_only=False):
    audit = dict(eligible_late_feeds=0, eligible_late_candidates=0, positives_after_edge_removal=0,
                 same_category_distinct_position_negative_encounters=0)
    result = {k: [] for k in FIELDS}
    for k in range(512):
        timestamp, uid, size, offset, feed = [read('train', k, f) for f in ('timestamp','uid','size','offset','feed')]
        period = timestamp < CUTOFF if earlier else timestamp >= CUTOFF
        use = period & ~np.isin(uid, blocked)
        ids = np.flatnonzero(use)
        if not len(ids):
            continue
        iid, target, cat, pos = [read('train', k, f) for f in ('iid','target','cat','pos')]
        end = np.maximum.reduceat(pos,offset[:-1]); last = np.repeat(end,size)
        admissible = (pos>0)&(pos<last)&((last>=30)|(pos!=last-2))&(iid>0)
        positives = np.flatnonzero((target>0) & admissible & np.repeat(use,size))
        owner = np.searchsorted(offset[1:], positives, side='right')
        audit['eligible_late_feeds'] += len(ids)
        audit['eligible_late_candidates'] += int(size[ids].sum())
        audit['positives_after_edge_removal'] += len(positives)
        for j in range(0,len(owner),2048):
            pp = positives[j:j+2048]; g = owner[j:j+2048]
            slots = np.arange(size[g].max())[None,:]
            ix = np.minimum(offset[g,None]+slots, len(iid)-1)
            good = (slots < size[g,None]) & (target[ix] == 0) & admissible[ix]
            good &= (cat[pp,None]==cat[ix]) & (iid[pp,None]!=iid[ix]) & (pos[pp,None]!=pos[ix])
            if near_only:
                good &= np.abs(pos[pp,None]-pos[ix])<=10
            a,b = np.nonzero(good); q=ix[a,b]; a=pp[a]
            lo = np.minimum(iid[a],iid[q]); hi=np.maximum(iid[a],iid[q]); low=iid[a]==lo
            who = np.searchsorted(offset[1:],a,side='right')
            result['key'].append((lo.astype('u8')<<np.uint64(32)) | hi.astype('u8'))
            result['low_won'].append(low)
            result['uid'].append(uid[who]); result['feed'].append(feed[who])
            result['gap'].append(np.where(low,pos[q]-pos[a],pos[a]-pos[q]).astype('i2'))
            audit['same_category_distinct_position_negative_encounters'] += len(a)
    return {k:np.concatenate(data) for k,data in result.items()}, audit


def match(x, nearby=False, same_order=False):
    use = np.abs(x['gap'])<=10 if nearby else np.ones(len(x['key']),bool)
    rows = np.flatnonzero(use)
    # A key and the pre-impression relative screen order define the stricter exact-match stratum.
    strata = x['key'][rows] * np.uint64(2) + (x['gap'][rows] > 0 if same_order else np.uint64(0))
    order = np.lexsort((x['feed'][rows], x['low_won'][rows], strata))
    s = strata[order]; rows=rows[order]; st=np.r_[0,1+np.flatnonzero(s[1:]!=s[:-1])]; en=np.r_[st[1:],len(s)]
    both = (en-st>=2) & (x['low_won'][rows[st]] != x['low_won'][rows[en-1]])
    crossing=np.flatnonzero(both); taken=set();keys=set(); left=[];right=[]; choices=set()
    for g in crossing[np.argsort(mix(s[st[crossing]]),kind='stable')]:
        ix=rows[st[g]:en[g]]; a=ix[x['low_won'][ix]]; b=ix[~x['low_won'][ix]]
        key=int(x['key'][ix[0]])
        if len(set(x['uid'][np.r_[a,b]].tolist()))<2:
            continue
        choices.add(key)
        if key in keys:
            continue
        options=((r,t) for r in a for t in b if x['uid'][r]!=x['uid'][t] and int(x['uid'][r]) not in taken and int(x['uid'][t]) not in taken)
        pair=next(options,None)
        if pair is None: continue
        a,b=pair; left.append(a); right.append(b); keys.add(key)
        taken.update([int(x['uid'][a]),int(x['uid'][b])])
    a=np.asarray(left,dtype='i8'); b=np.asarray(right,dtype='i8'); key=x['key'][a]
    sel=np.column_stack([key>>np.uint64(32),key%np.uint64(2**32),x['feed'][a],x['feed'][b],x['uid'][a],x['uid'][b]]).astype('i4')
    assert len(taken)==2*len(sel) and len(keys)==len(sel) and np.array_equal(x['key'][a],x['key'][b])
    return sel,dict(encounters=len(rows),exact_pairs_chosen_oppositely_by_distinct_buyers=len(choices),
                    buyer_disjoint_item_pairs=len(sel),buyers=2*len(sel),pair_sha256=hashlib.sha256(sel.tobytes()).hexdigest())


def raw_examples(sets):
    # Keep only queried buyer and item records. A feed may enter several diagnostics.
    wanted = {}
    for table in sets.values():
        for lo,hi,fa,fb,_,_ in table:
            wanted.setdefault(int(fa),set()).update((int(lo),int(hi)))
            wanted.setdefault(int(fb),set()).update((int(lo),int(hi)))
    feedids=np.fromiter(wanted,dtype='i4'); records={}; bank=vectors('train')
    for k in range(512):
        f=read('train',k,'feed'); take=np.flatnonzero(np.isin(f,feedids))
        if not len(take): continue
        off,uid,user,iid,idx,y=[read('train',k,z) for z in ('offset','uid','user','iid','idx','target')]
        for i in take:
            feed=int(f[i]);rows=slice(off[i],off[i+1]); candidate_ids=iid[rows]; requested=wanted[feed]
            matches={int(candidate_ids[j]):(int(idx[rows][j]),int(y[rows][j])) for j in np.flatnonzero(np.isin(candidate_ids,list(requested)))}
            assert len(matches)==len(requested)
            records[feed]=(int(uid[i]),user[i].copy(),matches)
    pairs={}
    for tag,sel in sets.items():
        users=np.empty((len(sel),4,128),'i1');items=np.empty((len(sel),4),'i4'); indices=np.empty((len(sel),4),'i4')
        for j,(lo,hi,fa,fb,ua,ub) in enumerate(sel):
            for start,(feed,pid,win,lose) in enumerate(((fa,ua,lo,hi),(fb,ub,hi,lo))):
                uid,vec,cand=records[int(feed)];assert uid==pid and cand[win][1]==1 and cand[lose][1]==0
                sl=slice(start*2,start*2+2);users[j,sl]=vec;items[j,sl]=(win,lose);indices[j,sl]=(cand[win][0],cand[lose][0])
        item_vec=np.asarray(bank[np.maximum(indices,0)]);item_vec[indices<0]=0
        dots=np.zeros(indices.shape,dtype='f8');valid=np.zeros(indices.shape,dtype=bool)
        for j in range(0,len(sel),4096):
            sl=slice(j,j+4096);u=users[sl].astype('f8');v=item_vec[sl].astype('f8');norm=np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
            valid[sl]=norm>0;dots[sl]=(u*v).sum(-1)/np.where(norm>0,norm,1)
        cos=dots[:,::2]-dots[:,1::2]
        pairs[tag]=(users.reshape(-1,128),items.ravel(),cos,valid.all(1),item_vec.reshape(-1,128))
    return pairs


def counts(diff):
    diff=np.asarray(diff);return dict(correct=int((diff>0).sum()),wrong=int((diff<0).sum()),ties=int((diff==0).sum()),accuracy=float(((diff>0)+.5*(diff==0)).mean()) if len(diff) else None)


def prepare(earlier=False, complete=False):
    WORK.mkdir(exist_ok=True,parents=True)
    early,banned=seen_buyers()
    blocked=np.unique(np.r_[0,banned] if earlier else np.r_[0,early,banned])
    x,audit=menu_blocks(blocked,earlier,near_only=earlier and not complete)
    spec={'nearby':(True,False),'nearby_same_order':(True,True)}
    if not earlier:spec={'all':(False,False),**spec}
    if complete:spec={'same_order':(False,True)}
    sets={}
    for tag,rule in spec.items():
        sets[tag], audit[tag]=match(x,*rule)
    del x
    data={}; audit['cutoff']=CUTOFF
    audit['period']='earlier source' if earlier else 'later disjoint source'
    if earlier:
        audit={k.replace('eligible_late_','eligible_early_'):v for k,v in audit.items()}
    for tag,sel in sets.items(): data[tag+'_roster']=sel
    for tag,(users,iid,cos,valid,item_vec) in raw_examples(sets).items():
        data.update({tag+'_users':users,tag+'_iid':iid,tag+'_cos':cos,tag+'_valid':valid,tag+'_vectors':item_vec})
        audit[tag]['cosine_all']=counts(cos.sum(1));audit[tag]['cosine_both_vectors_observed']=counts(cos.sum(1)[valid]);audit[tag]['all_four_vectors_present']=int(valid.sum())
    prefix='complete-early-' if complete else ('early-' if earlier else '')
    np.savez(WORK/(prefix+'crossed-menu-examples.npz'),**data)
    path=HERE/(prefix+'crossed-menus.json');path.write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit),flush=True)


def evaluate():
    from .model import Scorer
    scorer=Scorer(WORK,'early'); result={}
    with np.load(WORK/'crossed-menu-examples.npz') as z:
        for tag in ('all','nearby','nearby_same_order'):
            us,items,cos=[z[tag+'_'+k] for k in ('users','iid','cos')]
            pop,person,sham,degree=scorer.many(us,items)
            # Positive and negative for the first buyer are reversed for the second buyer.
            out={}
            for name,score in [('popularity',pop),('personal',person),('sham',sham)]:
                score=np.asarray(score,'f8').reshape(-1,4);delta=(score[:,0]-score[:,1])+(score[:,2]-score[:,3]);out[name]=counts(delta)
                if name=='popularity':assert (delta==0).all()
                if name=='personal':
                    supported=np.asarray(degree).reshape(-1,4).min(1)>0
                    out['personal_both_supported']=counts(delta[supported]);out['cosine_both_supported']=counts(cos.sum(1)[supported]);out['both_ids_with_early_positive']=int(supported.sum())
            result[tag]=out
    (HERE/'crossed-predictions.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--score',action='store_true');parser.add_argument('--early-roster',action='store_true');parser.add_argument('--complete-early',action='store_true');args=parser.parse_args()
    if args.score:evaluate()
    else: prepare(earlier=args.early_roster or args.complete_early,complete=args.complete_early)
