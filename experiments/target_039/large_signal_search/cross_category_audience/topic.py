"""Fit typical collaborative coordinates by train-only product topic, from landmark listings."""
import json
import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from ..exact_covisits.data import FILES,SHARED,KEY,HIST
from ..episode_return.train import Codebook,TRAIN
from .factors import multiply
from .stage import HERE,WORK

def main():
    keys=np.load(WORK/'landmarks.npy')
    lookup=np.full(len(np.load(WORK/'counts.npy',mmap_mode='r')),-1,'i4')
    lookup[keys]=np.arange(len(keys),dtype='i4')
    nodes=np.full(len(keys),-1,'i4')
    donor=pl.read_parquet(SHARED/'donors.parquet')[KEY].to_numpy()
    ixcol='history__item_id__embedding_idx';catcol='history__category_id'
    book=Codebook(TRAIN)
    for j,p in enumerate(FILES):
        src=pl.read_parquet(p,columns=[KEY,HIST,ixcol,catcol])
        f=src[KEY].to_numpy()
        good=donor[np.searchsorted(donor,f).clip(max=len(donor)-1)]==f
        cand=src.filter(pl.Series(good)).select(HIST,ixcol,catcol).explode(HIST,ixcol,catcol).filter((pl.col(HIST)>0)&(pl.col(ixcol)>=0)&(pl.col(catcol)>=0))
        term=lookup[cand[HIST].to_numpy()]
        relevant=(term>=0)&(nodes[term.clip(0)]<0)
        sub=cand.filter(pl.Series(relevant)).unique(HIST,keep='first',maintain_order=True)
        if len(sub):nodes[lookup[sub[HIST].to_numpy()]]=book.nodes(sub[ixcol],sub[catcol])
        if (j+1)%128==0:print('landmark topics',j+1,int((nodes>=0).sum()),flush=True)
    np.save(WORK/'landmark-topic.npy',nodes)
    all_edges=np.memmap(WORK/'edges.bin',dtype='i4',mode='r').reshape(-1,2)
    buyers=[];terms=[]
    for j in range(0,len(all_edges),3_000_000):
        z=all_edges[j:j+3_000_000];t=lookup[z[:,1]];ok=t>=0
        buyers.append(z[ok,0]);terms.append(t[ok])
    buyers=np.concatenate(buyers);terms=np.concatenate(terms)
    vec=np.load(WORK/'buyers.npy',mmap_mode='r')
    mat=coo_matrix((np.ones(len(buyers),'f4'),(terms,buyers)),shape=(len(keys),len(vec))).tocsr()
    item=multiply(mat,vec)/np.diff(mat.indptr).clip(1)[:,None]
    nnode=54*64
    bins=np.bincount(nodes[nodes>=0],minlength=nnode)
    sums=np.empty((nnode,item.shape[1]),'f4')
    for j in range(item.shape[1]):sums[:,j]=np.bincount(nodes[nodes>=0],weights=item[nodes>=0,j],minlength=nnode)
    marginal=sums.sum(axis=0)/bins.sum()
    avg_cat=(sums.reshape(54,64,-1).sum(axis=1)+12*marginal)/(bins.reshape(54,64).sum(axis=1)[:,None]+12)
    avg=(sums+np.repeat(avg_cat,64,axis=0)*8)/(bins[:,None]+8)
    np.save(WORK/'means.npy',np.vstack((avg,marginal)).astype('f4'))
    print('center fit',len(keys),int(bins.sum()),flush=True)
if __name__=='__main__': main()
