"""Contrast two exact later actions in one slate with opposite logged competition labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from ...data.stage import WORK as ROOT,CUT
from ...subtypes import train,evaluate
from ....input_information.sequence_negatives.assess import hash64,pre_cut_buyers
from ....input_information.sequence_negatives.choice_pilot.data import get_features,Shard,parts,vectors,NF
from ..census import COLUMNS

HERE=Path(__file__).resolve().parent
WORK=ROOT/'recovered-zeros'/'credit'


def writer(tag):
    def save(key,value):
        (HERE/f'{tag}-{key}.json').write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    return save


def source():
    a=np.load(ROOT/'recovered-zeros'/'occurrences.npy',mmap_mode='r')
    f=pl.DataFrame({k:a[:,j] for j,k in enumerate(COLUMNS)})
    f=f.with_row_index('rid')
    plus=f.filter(pl.col('target')==1);neg=f.filter(pl.col('target')==0)
    col=['feed','rid','item','cat','position','event_type','event_source']
    pair=plus.select(col).join(neg.select(col),on='feed',suffix='_b')
    aa=pair['rid'].to_numpy();bb=pair['rid_b'].to_numpy()
    x,y=a[aa],a[bb]
    assert np.all(x[:,[0,1,3,4,10,11,15,16]]==y[:,[0,1,3,4,10,11,15,16]])
    assert np.all(x[:,5]!=y[:,5]) and np.all(x[:,12]!=y[:,12])
    same=x[:,6]==y[:,6];distance=abs(x[:,8]-y[:,8]);event=(x[:,13]==y[:,13])&(x[:,14]==y[:,14])
    sametype=x[:,13]==y[:,13];samesource=x[:,14]==y[:,14]
    fn=writer('data');stats={}
    for tag,filter_ in [('all',np.ones(len(x),bool)),('strict',x[:,15]>0),('early',x[:,16]==1),('held',x[:,16]==2)]:
        stats[tag]={}
        for name,take in [('all',filter_),('cat',filter_&same),('distance10',filter_&(distance<=10)),
          ('cat_dist10',filter_&same&(distance<=10)),('cat_dist10_type',filter_&same&(distance<=10)&sametype),
          ('cat_dist10_source',filter_&same&(distance<=10)&samesource),('cat_dist10_type_source',filter_&same&(distance<=10)&event),
          ('cat_dist10_type_source_24h',filter_&same&(distance<=10)&event&(x[:,11]<=86400)),
          ('cat_dist10_type_source_1h',filter_&same&(distance<=10)&event&(x[:,11]<=3600))]:
            stats[tag][name]=dict(pairs=int(take.sum()),feeds=len(np.unique(x[take,4])),buyers=len(np.unique(x[take,3])))
    fn('inventory',stats)
    print('counts',stats['early']['cat_dist10'],stats['early']['cat_dist10_type_source'],
          stats['held']['cat_dist10'],stats['held']['cat_dist10_type_source'],flush=True)
    bank=vectors('train')
    official=np.unique(np.concatenate([Shard(z,p).uid for z in ('val','test') for p in parts(z)]))
    earlier=pre_cut_buyers()
    ids1=np.minimum(x[:,5],y[:,5]).astype('u8');ids2=np.maximum(x[:,5],y[:,5]).astype('u8')
    pairhash=hash64(ids1*np.uint64(2**32)+ids2)
    for tag,mask in [('primary',same&(distance<=10)),('same_event',same&(distance<=10)&event)]:
        dest=WORK/tag;dest.mkdir(parents=True,exist_ok=True);rosters={};meta={}
        for side,code in [('fit',1),('hold',2)]:
            use=np.flatnonzero(mask&(x[:,16]==code))
            choices=use[np.lexsort((pairhash[use],distance[use],x[use,4]))]
            choices=choices[np.r_[True,np.diff(x[choices,4])!=0]]
            chosen=choices[np.lexsort((hash64(x[choices,4].astype('u8')+312709),x[choices,3]))]
            chosen=chosen[np.r_[True,np.diff(x[chosen,3])!=0]]
            s,t=x[chosen],y[chosen];n=len(s)
            assert np.all(s[:,3]>0) and not np.intersect1d(s[:,3],official[official>0]).size
            if code==1:assert np.all(s[:,10]+s[:,11]<CUT)
            else:assert np.all(s[:,10]>=CUT) and not np.intersect1d(s[:,3],earlier).size
            out=dict(shard=s[:,0],local=s[:,1],feed=s[:,4],uid=s[:,3],old_t=s[:,10],new_t=s[:,10]+s[:,11],strict=s[:,15],
                 items=np.c_[s[:,5],t[:,5]],category=np.c_[s[:,6],t[:,6]],positions=np.c_[s[:,8],t[:,8]],
                 slots=np.c_[s[:,2],t[:,2]],observed_type=np.c_[s[:,13],t[:,13]],observed_source=np.c_[s[:,14],t[:,14]],
                 added_order_slots=np.c_[s[:,12],t[:,12]],size=np.empty(n,'i4'),X=np.empty((n,2,NF),'f4'))
            for sh in np.unique(s[:,0]):
                d=Shard('train',int(sh))
                for j in np.flatnonzero(s[:,0]==sh):
                    local=int(s[j,1]);rows=d.offset[local]+out['slots'][j]
                    assert d.feed[local]==out['feed'][j] and np.array_equal(d.target[rows],[1,0])
                    assert np.array_equal(d.iid[rows],out['items'][j]) and np.array_equal(d.pos[rows],out['positions'][j])
                    out['size'][j]=d.size[local]
                    out['X'][j],_,cat=get_features(d,local,out['slots'][j],bank)
                    np.testing.assert_array_equal(cat,out['category'][j])
            np.savez(dest/(side+'.npz'),**out)
            rosters[side]=s[:,3]
            meta[side]=dict(buyers=n,strict=int((s[:,15]>0).sum()),same_future_event=int(event[chosen].sum()),gap1h=int((s[:,11]<=3600).sum()),
                            gap24h=int((s[:,11]<=86400).sum()),positive_logged_higher=int((s[:,8]<t[:,8]).sum()))
        assert not np.intersect1d(rosters['fit'],rosters['hold']).size
        writer(tag)('roster',meta);print(tag,meta,flush=True)


def probes(tag):
    dest=WORK/tag;d=dict(np.load(dest/'hold.npz'));ev=d['observed_type'];so=d['observed_source']
    masks=dict(all=np.ones(len(ev),bool),same_event=(ev[:,0]==ev[:,1])&(so[:,0]==so[:,1]),strict=d['strict']>0,
               gap1h=d['new_t']-d['old_t']<=3600,gap24h=d['new_t']-d['old_t']<=86400,
               positive_logged_higher=d['positions'][:,0]<d['positions'][:,1],
               positive_logged_lower=d['positions'][:,0]>d['positions'][:,1])
    out={}
    for arm in train.ARMS:
        p=np.load(dest/f'hold-{arm}.npy');delta=p[:,0]-p[:,1]
        out[arm]={k:dict(pairs=int(m.sum()),correct=int((delta[m]>0).sum()),ties=int((delta[m]==0).sum()),
                    accuracy=float(((delta[m]>0)+.5*(delta[m]==0)).mean()) if m.any() else None) for k,m in masks.items()}
    writer(tag)('held-choices',out)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=['data','fit','evaluate']);parser.add_argument('arm',nargs='?',default='primary',choices=['primary','same_event'])
    args=parser.parse_args()
    if args.step=='data':source()
    elif args.step=='fit':
        train.main(WORK/args.arm,writer(args.arm));probes(args.arm)
    else:evaluate.main(WORK/args.arm,writer(args.arm))
if __name__=='__main__':main()
