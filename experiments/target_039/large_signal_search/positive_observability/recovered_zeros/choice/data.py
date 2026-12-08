import json
from pathlib import Path
import numpy as np
from ...data.stage import WORK as SOURCE,CUT
from ....input_information.sequence_negatives.choice_pilot.data import Shard,parts,vectors,get_features,NF
from ....input_information.sequence_negatives.assess import hash64,pre_cut_buyers

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-observed-zero-choices')
TAGS=('strict','anchor16')


def write(name,payload):
    (HERE/(name+'.json')).write_text(json.dumps(payload,indent=2)+'\n')


def select():
    obs=np.load(SOURCE/'recovered-zeros/occurrences.npy',mmap_mode='r')
    obs=obs[(obs[:,7]==0)&(obs[:,16]>0)]
    H=np.load(SOURCE/'history-tokens.npy',mmap_mode='r');size=np.load(SOURCE/'history-length.npy')
    with np.load(SOURCE/'roster.npz') as db:
        starts,lookup,succ=[db[k] for k in ('starts','look','succ')]
    eligible=[]
    tally={tag:{side:{k:0 for k in ['observed_rows','has_control','candidate_pairs']} for side in ['fit','hold']} for tag in TAGS}
    i32=np.iinfo(np.uint32).max
    for p in np.unique(obs[:,0]):
        shard=Shard('train',int(p));block=obs[obs[:,0]==p]
        gsize=np.unique(block[:,1],return_index=True,return_counts=True)
        ctx=np.load(SOURCE/'anchor16'/f'{p:03d}'/'context.npy',mmap_mode='r')
        for g,first,nrec in zip(*gsize):
            ks=block[first:first+nrec];assert np.all(ks[:,1]==g)
            raw=slice(shard.offset[g],shard.offset[g+1]);ids=shard.iid[raw];cat=shard.cat[raw];pos=shard.pos[raw];target=shard.target[raw]
            glob=starts[p]+g;pr=lookup[glob];nx=lookup[succ[glob]]
            assert pr>=0 and nx>=0 and ctx[g,6]==1
            old=(H[pr,:size[pr]] & i32).astype('i4')
            nxt=(H[nx,:size[nx]] & i32).astype('i4')
            added=ctx[g,4];over=ctx[g,5];new=nxt[:added];tail=nxt[added+over:]
            # All newer positions can be checked: its retained overlap is a prefix
            # of the older history and therefore already part of the older exclusion.
            unique,inverse,counts=np.unique(ids,return_inverse=True,return_counts=True)
            absent=(target==0)&(ids>0)&(counts[inverse]==1)&~np.isin(ids,np.unique(np.r_[old,nxt]))
            for record in ks:
                a=record[2];last=record[9];later=record[12];side='fit' if record[16]==1 else 'hold'
                assert target[a]==0 and ids[a]==record[5] and pos[a]==record[8] and cat[a]==record[6]
                assert counts[inverse[a]]==1 and new[later]==ids[a] and np.sum(new==ids[a])==1 and ids[a] not in old and ids[a] not in tail
                assert last==np.max(pos[target==1],initial=-1)
                same=(cat==cat[a])&(abs(pos-pos[a])<=10)&((pos<=last)==(pos[a]<=last))
                options=np.flatnonzero(absent&same)
                for tag in TAGS:
                    if tag=='strict' and not record[15]:continue
                    s=tally[tag][side];s['observed_rows']+=1;s['has_control']+=int(bool(len(options)));s['candidate_pairs']+=len(options)
                if not len(options):continue
                h=hash64(ids[options].astype('u8')+903813)
                best=options[np.lexsort((h,abs(pos[options]-pos[a])))[0]]
                eligible.append([*record,best,ids[best],pos[best],len(options)])
    return np.array(eligible,'i4'),tally


def main():
    keep,stats=select();bank=vectors('train');prior=pre_cut_buyers()
    official=np.unique(np.concatenate([Shard(t,p).uid for t in ['val','test'] for p in parts(t)]))
    for tag in TAGS:
        dest=WORK/tag;dest.mkdir(parents=True,exist_ok=True)
        for key,side in [('fit',1),('hold',2)]:
            z=keep[keep[:,16]==side]
            if tag=='strict':z=z[z[:,15]!=0]
            h=hash64(z[:,4].astype('u8')*np.uint64(2**32)+z[:,5].astype('u8')+178091)
            order=np.lexsort((h,z[:,3]));z=z[order];z=z[np.r_[True,np.diff(z[:,3])!=0]]
            assert not np.intersect1d(z[:,3],official[official>0]).size
            if key=='fit':assert np.max(z[:,10]+z[:,11])<CUT
            else:assert np.min(z[:,10])>=CUT and not np.intersect1d(z[:,3],prior).size
            n=len(z);X=np.zeros((n,2,NF),'f4');category=np.zeros((n,2),'i4');size=np.zeros(n,'i4')
            for p in np.unique(z[:,0]):
                shard=Shard('train',int(p))
                for j in np.flatnonzero(z[:,0]==p):
                    rr=z[j];g=rr[1];slots=rr[[2,17]]
                    X[j],_,category[j]=get_features(shard,g,slots,bank)
                    size[j]=shard.size[g]
                    assert category[j,0]==category[j,1]==rr[6] and shard.feed[g]==rr[4] and shard.uid[g]==rr[3]
            np.savez(dest/(key+'.npz'),X=X,uid=z[:,3],feed=z[:,4],shard=z[:,0],local=z[:,1],old_t=z[:,10],
                     new_t=z[:,10]+z[:,11],positions=z[:,[8,19]],items=z[:,[5,18]],slots=z[:,[2,17]],category=category,
                     size=size,before_last=z[:,8]<=z[:,9],choices=z[:,20],soft_only=z[:,15]==0)
            stats[tag][key].update(buyers=n,within24h=int((z[:,11]<=86400).sum()),within1h=int((z[:,11]<=3600).sum()),
                  before_last_positive=int((z[:,8]<=z[:,9]).sum()),after_last_positive=int((z[:,8]>z[:,9]).sum()),
                  lower_position_chosen=int((z[:,8]>z[:,19]).sum()),higher_position_chosen=int((z[:,8]<z[:,19]).sum()),
                  median_distance=float(np.median(abs(z[:,8]-z[:,19]))),soft_only=int((z[:,15]==0).sum()))
            print(tag,key,stats[tag][key],flush=True)
    write('source',stats)


if __name__=='__main__':main()
