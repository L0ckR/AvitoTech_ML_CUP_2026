"""Recompute the original FDX history counts and co-visits from the bounded, strictly older donor histories."""
import hashlib
import json
from pathlib import Path
import numpy as np
import numba as nb
from avito_ranker.data.flatten import feed_layout, read_feeds, read_flat
from avito_ranker.features import covisitation
from ..dec04_native.panel import OUT as NATIVE
from ..dec04_signal.collaborative import roster
from ..fdx_pilot.train import training_indices

OUT=NATIVE.parent/'dec04_bounded_covis'
NAMES=('seq_cv_invd20','seq_cv_pop','seq_cv_norm','it_hist_all_luo','it_hist_et1_luo','it_hist_et2_luo','it_hist_et3_luo','it_hist_et4_luo')


@nb.njit(parallel=True,cache=True)
def score(feeds,co,n,ho,h,uid,ts,ci,hi,hpos,outoff,out,
          items,types,starts,lengths,owners,times,first,count,seq,pos):
    for j in nb.prange(len(feeds)):
        f=feeds[j]
        keys=np.full(1024,-1,np.int32)
        weight=np.zeros(1024,np.float32)
        for t in range(h[f]):
            x=hi[ho[f]+t]
            if x<=0:continue
            k=(x*2654435761)&1023
            while keys[k]>=0 and keys[k]!=x:k=(k+1)&1023
            keys[k]=x
            weight[k]=max(weight[k],.95**hpos[ho[f]+t])
        for z in range(n[f]):
            a=ci[co[f]+z]
            if a<=0 or a>=len(first) or count[a]==0:continue
            lo=first[a];end=lo+count[a]
            # Occurrences of each item are sorted by donor time. Discard future and simultaneous requests.
            l=lo;r=end
            while l<r:
                m=(l+r)//2
                if times[seq[m]]<ts[f]:l=m+1
                else:r=m
            end=l
            lo=max(lo,end-3000)
            tally=np.zeros(5,np.int32)
            affinity=0.
            for e in range(lo,end):
                s=seq[e]
                if uid[f]>0 and uid[f]==owners[s]:continue
                p=pos[e];head=starts[s]
                tally[0]+=1
                et=types[head+p]
                if 1<=et<=4:tally[et]+=1
                if h[f]==0:continue
                for q in range(max(0,p-20),min(lengths[s],p+21)):
                    x=items[head+q]
                    if x==a or x<=0:continue
                    k=(x*2654435761)&1023
                    while keys[k]>=0 and keys[k]!=x:k=(k+1)&1023
                    if keys[k]==x:affinity+=weight[k]/abs(q-p)
            row=outoff[j]+z
            if h[f]:
                out[row,0]=affinity
                out[row,1]=tally[0]
                out[row,2]=affinity/np.sqrt(1.+tally[0])
            for t in range(5):out[row,3+t]=tally[t]


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    table,donors=roster()
    ts=table['timestamp'].to_numpy()
    donors=donors[np.argsort(ts[donors],kind='stable')]
    index=covisitation.SequenceIndex([('train',donors,True)])
    _,_,ho,nh=feed_layout(table)
    types=np.empty(len(index.items),dtype='i1')
    covisitation._gather(donors,ho,nh,read_flat('train','hist_event_type'),index.starts,types)
    if np.any(np.diff(index.times)<0):raise ValueError('Donor times must ascend')
    largest=int(index.item_ids.max())
    first=np.zeros(largest+1,'i4');count=np.zeros_like(first)
    first[index.item_ids]=index.first;count[index.item_ids]=index.count
    print('index',len(donors),len(index.items),len(index.item_ids),flush=True)
    fields=(index.items,types,index.starts,index.lengths,index.users,index.times,
            first,count,index.occ_sequence,index.occ_position)
    receipts={}
    for split in ('val','test','train'):
        f=read_feeds(split)
        co,n,ho,h=feed_layout(f)
        ids=training_indices(len(f),630242,20261202)[:630241] if split=='train' else np.arange(len(f))
        start=np.r_[0,np.cumsum(n[ids])]
        np.savez(OUT/f'{split}-roster.npz',ids=ids,off=start)
        file=OUT/f'{split}.npy'
        mark=OUT/f'{split}.json'
        if mark.is_file() and file.is_file():
            receipts[split]=json.loads(mark.read_text());continue
        tmp=OUT/f'{split}.partial.npy'
        dest=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=(int(start[-1]),len(NAMES)))
        ci,hi,hpos=[read_flat(split,s) for s in ('cand_item_id','hist_item_id','hist_hpos')]
        uid=f['user_id'].to_numpy();t=f['timestamp'].to_numpy()
        total=np.zeros(len(NAMES),'i8')
        for j in range(0,len(ids),2048):
            sel=ids[j:j+2048]
            rel=start[j:j+len(sel)]-start[j]
            local=np.zeros((start[j+len(sel)]-start[j],len(NAMES)),dtype='f4')
            score(sel,co,n,ho,h,uid,t,ci,hi,hpos,rel,local,*fields)
            total+=(local>0).sum(axis=0)
            dest[start[j]:start[j+len(sel)]]=local
            if j%32768==0:print(split,j,len(ids),flush=True)
        del dest
        tmp.replace(file)
        receipts[split]=dict(query_feeds=len(ids),rows=int(start[-1]),columns=NAMES,nonzero=total.tolist(),
            donor_feeds=len(donors),donor_id_sha256=hashlib.sha256(donors.astype('<i8').tobytes()).hexdigest(),
            donor_rule='one last eligible history per known train buyer plus anonymous slates, only strictly earlier and other known buyers at scoring')
        mark.write_text(json.dumps(receipts[split],indent=2)+'\n')
        print(split,total.tolist(),flush=True)
    (OUT/'results.json').write_text(json.dumps(receipts,indent=2)+'\n')

if __name__=='__main__':main()
