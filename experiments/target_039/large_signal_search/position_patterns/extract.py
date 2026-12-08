"""Raw train occupancy patterns and an exchangeable reference with identical two last slots."""
from pathlib import Path
import json
import numpy as np
import polars as pl

from ..partial_shuffle.profile import INVENTORY, CUT

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-position-patterns'); WIDTH=300


def features(mask,stop,n):
    # The last two observed slots are fixed. The positional shape uses only the preceding available slots.
    x=np.arange(WIDTH); inside=x<stop[:,None]; seen=mask&inside; gap=inside&~seen
    hole=gap.sum(1); count=seen.sum(1); den=stop.clip(1);p=hole/den
    blocks=[n,stop]
    def norm(k,h):
        return (h-k*p)/np.sqrt(np.maximum(.05,k*p*(1-p)*np.maximum(0,(stop-k))/np.maximum(1,stop-1)))
    prefix=np.cumsum(gap,axis=1,dtype=np.int16)
    z=prefix-np.minimum(x+1,stop[:,None])*p[:,None]
    denom=np.sqrt(np.maximum(.1,stop*p*(1-p)))
    blocks.extend([z.max(1)/denom,z.min(1)/denom,(z*inside).sum(1)/den/denom])
    for a in (1,2,3,4,5,6,7):
        k=stop*a//8; blocks.append(norm(k,prefix[np.arange(len(n)),(k-1).clip(0)]*(k>0)))
    for step in (1,2,3,4,5,8,10,15,20,30):
        pair=(gap[:,:-step]&gap[:,step:]).sum(1);valid=(stop-step).clip(0)
        expect=valid*p*(hole-1).clip(0)/(den-1).clip(1)
        blocks.append((pair-expect)/np.sqrt(np.maximum(.2,expect)))
    for step in (2,3,4,5,6,8,10,15,20,30):
        per=[]
        for phase in range(step):
            k=(stop-1-phase)//step+1;per.append(norm(k,gap[:,phase::step].sum(1)))
        blocks.extend([np.max(per,axis=0),np.min(per,axis=0)])
    return np.array(blocks,dtype='f4').T.copy()


def main():
    WORK.mkdir(exist_ok=True);paths=sorted(json.loads(INVENTORY.read_text()).values());assert len(paths)==128
    rng=np.random.default_rng(202611238);out=[];x=np.arange(WIDTH)
    for i,path in enumerate(paths):
        tab=pl.read_parquet(path,columns=['feed_id','user_id','timestamp','pos','target'])
        dup=tab.filter(pl.col('pos').list.n_unique()!=pl.col('pos').list.len());dup.write_parquet(WORK/f'duplicated-{i:03}.parquet');tab=tab.filter(pl.col('pos').list.n_unique()==pl.col('pos').list.len())
        fid,uid,ts=[tab[k].to_numpy() for k in ('feed_id','user_id','timestamp')]
        n=tab['pos'].list.len().to_numpy().astype('i4');p=tab['pos'].explode().to_numpy();y=tab['target'].explode().to_numpy()
        ids=np.repeat(np.arange(len(fid)),n);assert p.max()<WIDTH and p.min()>=0 and np.all(n>=2)
        mask=np.zeros((len(fid),WIDTH),bool);mask[ids,p]=1;assert np.array_equal(mask.sum(1),n)
        last=WIDTH-1-np.argmax(mask[:,::-1],1);mask[np.arange(len(fid)),last]=0
        second=WIDTH-1-np.argmax(mask[:,::-1],1);mask[np.arange(len(fid)),last]=1
        keys=rng.random(mask.shape,dtype='f4');keys[x>=second[:,None]]=2
        # Assign exactly N-2 slots uniformly below the penultimate slot, then restore both anchors.
        order=np.argsort(keys,axis=1,kind='stable');null=np.zeros_like(mask)
        rr,cc=np.where(x<(n-2)[:,None]);null[rr,order[rr,cc]]=1;null[np.arange(len(fid)),last]=1;null[np.arange(len(fid)),second]=1
        assert np.array_equal(null.sum(1),n)
        rank=np.cumsum(mask,axis=1)[ids,p]-1;nt=np.bincount(ids,weights=y)
        edge=(n[ids]-1-2*rank)/(n[ids]-1)
        isin=(rank>0)&(rank<n[ids]-1); inside_pos=np.bincount(ids,weights=y*isin)
        ah=np.packbits(mask,axis=1,bitorder='little');cn=np.packbits(null,axis=1,bitorder='little')
        data={'feed':fid,'uid':uid,'time':ts,'n':n,'last':last,'second':second,'pos_count':nt,'rank_bias':np.bincount(ids,weights=y*edge)/nt.clip(1),'interior_pos':inside_pos,'interior_bias_sum':np.bincount(ids,weights=y*isin*edge),'terminal':mask[:,0].astype('i1'),'last_positive':np.bincount(ids,weights=y*(p==last[ids])),'second_positive':np.bincount(ids,weights=y*(p==second[ids])),'has_first_positive':np.bincount(ids,weights=y*(rank==0)),'bits':ah,'null_bits':cn,'x':features(mask,second,n),'xn':features(null,second,n)}
        out.append(data)
        if (i+1)%32==0: print('raw',i+1,flush=True)
    out={k:np.concatenate([e[k] for e in out]) for k in out[0]}; assert len(np.unique(out['feed']))==len(out['feed'])
    np.savez(WORK/'raw.npz',**out)

if __name__=='__main__': main()
