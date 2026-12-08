"""Separate the anchor's original binary target from its identity on fixed held-source predictions."""
import numpy as np
from .data import WORK,NA,NO,Shard,save
from .fit import measures


def main():
    roster=np.load(WORK/'roster.npy');m=roster[:,7]==2;held=roster[m]
    off=np.load(WORK/'offset.npy');use=np.repeat(m,np.diff(off))
    y=np.load(WORK/'label.npy')[use];model=np.load(WORK/'model.npz')
    common=np.load(WORK/'common.npy',mmap_mode='r')[use]
    scores={};repl_positive=np.empty(len(held),bool);part=-1
    for j,(p,g,feed,uid,a,b,s,split,n,pos,gap,strict) in enumerate(held):
        if p!=part:part=p;sh=Shard('train',int(p))
        repl_positive[j]=bool(sh.target[sh.offset[g]+s])
    nc=NA+NO;w=model['real_coef'];scale=model['real_scale'];center=model['real_center']
    static=np.clip((common[:,:NA]-center[:NA])/scale[:NA],-6,6)@w[:NA]
    for tag in ('real','sham'):
        x=np.load(WORK/(tag+'.npy'),mmap_mode='r')[use]
        scores[tag]=static+np.clip((x-center[nc:])/scale[nc:],-6,6)@w[nc:]
    out={}
    for tag,mask in [('replacement_positive',repl_positive),('replacement_zero',~repl_positive),
                     ('strict',held[:,11]>0),('within_24h',held[:,10]<=86400)]:
        sz=held[mask,8];rows=np.repeat(mask,held[:,8]);r=np.r_[0,sz.cumsum()];g=np.repeat(np.arange(len(sz)),sz)
        out[tag]={k:measures(sc[rows],r,g,y[rows]) for k,sc in scores.items()}
    save('conditional-controls',out)
if __name__=='__main__':main()
