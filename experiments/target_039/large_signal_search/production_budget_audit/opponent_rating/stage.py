"""One complete first impression per eligible known buyer, then condition on one choice."""
import json
from pathlib import Path

import numpy as np

from ...sequential_transducer.data import ROOT
from ...metric_calibrated_training.policy.method import segment_indices

HERE=Path(__file__).resolve().parent
W=Path('/tmp/avito-opponent-rating')
CUT=1789603200
NB=8*25*8*64


def save(p,obj):
    p.write_text(json.dumps(obj,indent=2)+'\n')


def load(name,keys):
    return {k:np.load(W/name/(k+'.npy'),mmap_mode='r') for k in keys}


def main():
    W.mkdir(exist_ok=True)
    paths=sorted((ROOT/'train').glob('[0-9][0-9][0-9]'));assert len(paths)==512
    with np.load('/tmp/avito-returned-listing/roster.npz') as z:f,u,t=(z[k] for k in ('feed','uid','time'))
    excluded=np.load('/tmp/avito-production-budget-audit/excluded.npy')
    keep=np.flatnonzero((u>0)&~np.isin(u,excluded))
    order=keep[np.lexsort((f[keep],t[keep],u[keep]))]
    first=order[np.r_[True,np.diff(u[order])!=0]]
    assert len(first)==len(np.unique(u[keep])) and not np.isin(u[first],excluded).any()
    mask=np.zeros(f.max()+1,bool);mask[f[first]]=True
    # A repeated positive ID would break the independent per-ID Bernoulli control.
    # Identify such source menus from raw item occurrences prior to looking at their target.
    repeated=[]
    for p in paths:
        quality=json.loads((Path('/tmp/avito-production-budget-audit/strict-parts')/(p.name+'.json')).read_text())
        if not quality['candidate_repeat_occurrences']:continue
        iid=np.load(p/'iid.npy');off=np.load(p/'offset.npy');feed=np.load(p/'feed.npy')
        for g,(a,b) in enumerate(zip(off[:-1],off[1:])):
            if len(np.unique(iid[a:b]))!=b-a:repeated.append(int(feed[g]))
    mask[np.asarray(repeated,'i4')]=False
    totals={s:dict(cases=0,rows=0,multi=0) for s in ('train','hold')}
    parts=[]
    for p in paths:
        with np.load('/tmp/avito-production-budget-audit/strict-parts/'+p.name+'-roster.npz') as a:
            feed=a['feed'];uid=a['user'];ts=a['time'];n=a['size'];m=a['positives']
        canonical=np.load(p/'feed.npy');lookup=np.argsort(feed);align=lookup[np.searchsorted(feed[lookup],canonical)]
        feed,uid,ts,n,m=(v[align] for v in [feed,uid,ts,n,m]);np.testing.assert_array_equal(feed,canonical)
        np.testing.assert_array_equal(n,np.load(p/'size.npy'))
        saved={}
        for name,side in [('train',ts<CUT),('hold',ts>=CUT)]:
            elig=mask[feed]&side;chosen=np.flatnonzero(elig&(m==1));saved[name]=chosen
            totals[name]['multi']+=int(np.sum(elig&(m>1)));totals[name]['cases']+=len(chosen)
            totals[name]['rows']+=int(n[chosen].sum())
        parts.append(saved)
    print('roster',totals,flush=True)
    arr={};cursor={}
    for split,stat in totals.items():
        folder=W/split;folder.mkdir(exist_ok=True)
        arr[split]={};cursor[split]=[0,0]
        for k,typ,count in [('item','i4','rows'),('cell','i4','rows'),('y','i1','rows'),('size','i4','cases'),('chosen','i2','cases'),('f','i4','cases'),('uid','i4','cases'),('time','i4','cases'),('strata','i2','cases')]:
            arr[split][k]=np.lib.format.open_memmap(folder/(k+'.npy'),mode='w+',dtype=typ,shape=(stat[count],))
    # Exact lower positions, then expanding bins for deeper position.
    breaks=np.array([1,2,3,4,5,6,7,8,9,10,12,15,20,25,30,40,50,65,80,100,125,150,200,250])
    binsize=np.array([10,20,30,50,80,120,180])
    for p,part in zip(paths,parts):
        z={k:np.load(p/(k+'.npy'),mmap_mode='r') for k in ('iid','offset','cat','pos','target','size','feed','uid','timestamp')}
        for split,grp in part.items():
            row,off=segment_indices(z['offset'],grp)
            n=np.diff(off);st=off[:-1];pos=z['pos'][row].astype('i4');cat=z['cat'][row].astype('i4')
            assert np.all((cat>=0)&(cat<64))
            maxpos=np.maximum.reduceat(pos,st);dist=np.repeat(maxpos,n)-pos
            edge=np.select([dist==0,dist==1,(dist==2)&(np.repeat(maxpos,n)<30),dist==2,dist<=5,dist<=12,dist<=32],[0,1,2,3,4,5,6],default=7)
            sizebin=np.searchsorted(binsize,n,side='right')
            cell=((np.repeat(sizebin,n)*25+np.searchsorted(breaks,pos,side='right'))*8+edge)*64+cat
            assert cell.max()<NB
            target=z['target'][row];take=np.flatnonzero(target)-st
            assert np.all((take>=0)&(take<n))
            f0,r0=cursor[split];fg=slice(f0,f0+len(grp));rr=slice(r0,r0+len(row));a=arr[split]
            for k,v in [('item',z['iid'][row]),('cell',cell),('y',target)]:a[k][rr]=v
            # First canonical slot category used only for label-independent sampling groups in null.
            firstpos=np.minimum.reduceat(pos,st);attr=np.minimum.reduceat(np.where(pos==np.repeat(firstpos,n),cat,65),st)
            for k,v in [('f',z['feed'][grp]),('uid',z['uid'][grp]),('time',z['timestamp'][grp]),('size',n),('chosen',take),('strata',sizebin*64+attr)]:a[k][fg]=v
            cursor[split]=[fg.stop,rr.stop]
    for split,items in arr.items():
        assert cursor[split]==[totals[split]['cases'],totals[split]['rows']]
        for a in items.values():a.flush()
        ids=items['uid'];assert len(np.unique(ids))==len(ids) and not np.isin(ids,excluded).any()
        np.save(W/split/'off.npy',np.r_[0,items['size'].cumsum(dtype='i8')].astype('i4'))
    assert not np.intersect1d(arr['train']['uid'],arr['hold']['uid']).size
    save(HERE/'stage.json',dict(totals=totals,all_first_buyers=len(first),cut=CUT,max_prod_time=int(t.max()),min_official_time=1790024448,
         known_official_excluded=len(excluded),distinct_eligible_early_late_users=True,stage_shards=len(parts),excluded_duplicate_item_menus=repeated,nuisance_categories=NB))
    print('stage ready',flush=True)


if __name__=='__main__':main()
