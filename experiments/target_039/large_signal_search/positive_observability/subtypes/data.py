"""Build observed-vs-absent pairs conditional on both outcomes being original positives."""
import json
from pathlib import Path
import numpy as np
from ...input_information.sequence_negatives.choice_pilot.data import Shard,parts,vectors,get_features,NF
from ...input_information.sequence_negatives.assess import hash64,pre_cut_buyers
from ...input_information.sequence_negatives.stage import CUT

SOURCE=Path('/tmp/avito-positive-observability')
HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-observability-subtypes')


def write(name,value):
    (HERE/(name+'.json')).write_text(json.dumps(value,indent=2)+'\n')


def assignments(source=SOURCE):
    records=[];stats={};official=np.unique(np.concatenate([Shard(s,p).uid for s in ['val','test'] for p in parts(s)]))
    for part in parts('train'):
        folder=source/f'{part:03d}';s=Shard('train',part)
        st=np.load(folder/'status.npy',mmap_mode='r');ctx=np.load(folder/'context.npy',mmap_mode='r')
        assert len(st)==len(s.iid) and ctx.shape==(len(s.feed),8)
        one=np.add.reduceat((st==1).astype('i4'),s.offset[:-1]);two=np.add.reduceat((st==2).astype('i4'),s.offset[:-1])
        for tag,side in [('fit',1),('hold',2)]:
            if tag not in stats:stats[tag]={k:0 for k in ['paired_snapshots','confirmed_positive_rows','absent_positive_rows','positive_only_menu','absent_only_menu','mixed_menu','possible_pairs']}
            sel=(ctx[:,6]==1)&(ctx[:,7]==side);x=stats[tag]
            x['paired_snapshots']+=int(sel.sum());x['confirmed_positive_rows']+=int(one[sel].sum())
            x['absent_positive_rows']+=int(two[sel].sum());x['positive_only_menu']+=int((sel&(one>0)&(two==0)).sum())
            x['absent_only_menu']+=int((sel&(two>0)&(one==0)).sum())
            rows=np.flatnonzero(sel&(one>0)&(two>0));x['mixed_menu']+=len(rows)
            x['possible_pairs']+=int((one[rows]*two[rows]).sum())
            records.extend(np.c_[np.full(len(rows),side),np.full(len(rows),part),rows,s.uid[rows],s.feed[rows]])
    a=np.array(records,dtype='i4')
    result={}
    for tag,side in [('fit',1),('hold',2)]:
        z=a[a[:,0]==side]
        order=np.lexsort((hash64(z[:,4].astype('u8')+312709),z[:,3]));z=z[order]
        z=z[np.r_[True,np.diff(z[:,3])!=0]]
        assert z[:,3].min()>0 and not np.intersect1d(z[:,3],official[official>0]).size
        if side==2:assert not np.intersect1d(z[:,3],pre_cut_buyers()).size
        stats[tag]['distinct_buyers']=len(z);result[tag]=z
    assert not np.intersect1d(result['fit'][:,3],result['hold'][:,3]).size
    return result,stats


def main(source=SOURCE,work=WORK,writer=write):
    if not (source/'manifest.json').exists():raise FileNotFoundError('positive-observability manifest not published')
    work.mkdir(exist_ok=True)
    sets,stats=assignments(source)
    bank=vectors('train')
    for tag,roster in sets.items():
        n=len(roster);X=np.zeros((n,2,NF),'f4')
        d={k:np.empty((n,2),'i4') for k in ['category','items','positions','slots']}
        for key in ['size','old_t','new_t','next_shard','next_local','added','overlap','raw_one','raw_two']:
            d[key]=np.empty(n,'i4')
        d['uid']=roster[:,3];d['feed']=roster[:,4];d['shard']=roster[:,1];d['local']=roster[:,2]
        for p in np.unique(d['shard']):
            s=Shard('train',int(p));folder=source/f'{p:03d}'
            st=np.load(folder/'status.npy',mmap_mode='r');ctx=np.load(folder/'context.npy',mmap_mode='r')
            for r in np.flatnonzero(d['shard']==p):
                g=d['local'][r];sl=slice(s.offset[g],s.offset[g+1]);cand=s.iid[sl];pos=s.pos[sl].astype('i4')
                obs=np.flatnonzero(st[sl]==1);absent=np.flatnonzero(st[sl]==2)
                aa=np.repeat(obs,len(absent));bb=np.tile(absent,len(obs))
                assert len(aa)>0
                ids0=np.minimum(cand[aa],cand[bb]).astype('u8');ids1=np.maximum(cand[aa],cand[bb]).astype('u8')
                ix=np.lexsort((hash64(ids0*np.uint64(2**32)+ids1),abs(pos[aa]-pos[bb])))[0]
                loc=np.array([aa[ix],bb[ix]])
                assert np.array_equal(s.target[sl][loc],[1,1]) and cand[loc[0]]!=cand[loc[1]] and s.uid[g]==d['uid'][r] and s.feed[g]==d['feed'][r]
                v,_,cc=get_features(s,g,loc,bank)
                X[r]=v;d['category'][r]=cc;d['items'][r]=cand[loc];d['positions'][r]=pos[loc];d['slots'][r]=loc
                d['size'][r]=s.size[g];d['old_t'][r]=s.timestamp[g];d['new_t'][r]=ctx[g,2]
                d['next_shard'][r],d['next_local'][r]=ctx[g,:2]
                d['added'][r],d['overlap'][r]=ctx[g,4:6]
                d['raw_one'][r]=len(obs);d['raw_two'][r]=len(absent)
        if tag=='fit':assert d['new_t'].max()<CUT
        else:assert d['old_t'].min()>=CUT
        assert np.all(d['new_t']>d['old_t']) and d['added'].min()>0
        cat=d['category'];gap=d['new_t']-d['old_t'];dist=np.abs(np.diff(d['positions'],axis=1)).ravel()
        stats[tag].update(short_gap_24h=int((gap<=86400).sum()),short_gap_1h=int((gap<=3600).sum()),
             same_category=int((cat[:,0]==cat[:,1]).sum()),near10=int((dist<=10).sum()),strict_both=int(((cat[:,0]==cat[:,1])&(dist<=10)).sum()),
             selected_one_above=int((d['positions'][:,0]<d['positions'][:,1]).sum()),selected_one_below=int((d['positions'][:,0]>d['positions'][:,1]).sum()),
             median_gap_seconds=float(np.median(gap)),max_new_ts=int(d['new_t'].max()),min_old_ts=int(d['old_t'].min()))
        np.savez(work/(tag+'.npz'),**d,X=X)
        print(tag,stats[tag],flush=True)
    writer('source',stats)


if __name__=='__main__':main()
