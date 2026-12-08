"""Reconstruct fixed observed menus and profiles for one older impression per buyer."""
from pathlib import Path
import json
import numpy as np
import polars as pl
from scipy import sparse
from ..shared_assortment.stage import WORK as BANK
from ..shared_assortment.offers import OFFER
from ..choice_expert.data import WORK as CHOICE
from ..market.graph import RAW_TRAIN,RAW_VAL,embeddings
from ..episode_return.train import Codebook

HERE=Path(__file__).resolve().parent;WORK=Path('/tmp/avito-common-menu-choice');TOPICS=54*64
CUTOFF=1789344000

def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-7)

def aggregation(rows,topics,values,n):
    use=topics>=0;return sparse.coo_matrix((values[use].astype('f4'),(rows[use],topics[use])),shape=(n,TOPICS)).tocsr()

def profile(source,rows,root):
    tab=embeddings(root);user=source['user'][rows];hs=source['hist_idx'][rows,:24];ht=source['htype'][rows,:24];n=len(rows)
    out=np.zeros((n,256),'f4');out[:,:128]=unit(user.astype('f4'));decay=np.exp(-np.arange(24,dtype='f4')/10)
    for j in range(0,n,640):
        ix=hs[j:j+640];vec=unit(tab[ix.clip(0)].astype('f4'));weight=(ix>=0)*decay
        out[j:j+640,128:]=unit((weight[:,:,None]*vec).sum(1))
    return out

def main():
    donors=pl.read_parquet(BANK/'donors.parquet').sort('doc');offset=np.fromfile(BANK/'offsets.bin','i8');store=np.memmap(BANK/'offers.bin',OFFER,mode='r')
    with np.load(CHOICE/'train.npz') as data:
        feed=data['feed'];mapping=np.searchsorted(donors['feed_id'],feed).clip(max=len(donors)-1)
        ok=(donors['feed_id'].to_numpy()[mapping]==feed)&(np.diff(offset)[mapping]>0)
        pick=np.flatnonzero(ok);docs=mapping[pick];ts=data['timestamp'][pick];uid=data['uid'][pick];buyer=profile(data,pick,RAW_TRAIN);feed=feed[pick]
    # Each demonstration is a different known buyer. All validation buyers were excluded upstream.
    assert len(np.unique(uid))==len(uid) and np.min(uid)>0
    which=np.full(len(donors),-1,'i4');which[docs]=np.arange(len(docs));rows=[];nodes=[];p=[];y=[]
    for s in range(0,len(store),2000000):
        block=store[s:s+2000000];rr=which[block['doc']];keep=rr>=0
        rows.append(rr[keep]);nodes.append(block['node'][keep]);p.append(block['expected'][keep]);y.append((block['flags'][keep]>>1)&1)
    rows=np.concatenate(rows);nodes=np.concatenate(nodes);p=np.concatenate(p);y=np.concatenate(y)
    for name,w in [('count',np.ones_like(y)),('exposure',p),('positive',y)]:sparse.save_npz(WORK/(name+'.npz'),aggregation(rows,nodes,w,len(uid)))
    size=np.diff(offset)[docs].astype('i4');np.savez(WORK/'train.npz',feed=feed,uid=uid,ts=ts,buyer=buyer,size=size)
    with np.load(CHOICE/'val.npz') as data:
        n=len(data['feed']);vsize=np.diff(data['offset']).astype('i4');vrow=np.repeat(np.arange(n,dtype='i4'),vsize);book=Codebook(RAW_VAL);topic=book.nodes(data['cand_idx'],data['cat']);v=profile(data,np.arange(n),RAW_VAL);assert not np.intersect1d(uid,data['uid'][data['uid']>0]).size
        np.savez(WORK/'val.npz',buyer=v,size=vsize,topic=topic,feed=data['feed'],target=data['target'],item=data['item'],row=vrow)
        sparse.save_npz(WORK/'val-count.npz',aggregation(vrow,topic,np.ones_like(topic),n))
    print(len(uid),len(y),np.sum(ts<CUTOFF),len(nodes),flush=True)
if __name__=='__main__':main()
