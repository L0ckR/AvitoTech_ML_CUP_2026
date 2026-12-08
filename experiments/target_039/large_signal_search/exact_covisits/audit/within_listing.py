"""Same listing, different buyers: conditional excess of positives when an exact historical witness exists."""
import json
import numpy as np
import polars as pl
from .replay import HERE,groups,gains
from ..data import WORK,SHARED
from ...organic_choices.evaluate import baselines
from ...choice_expert.evaluate import FIT_END,TUNE_END


def measure(key,flags,labels):
    idx=np.argsort(key,kind='stable');st,ns=groups(key[idx]);counts=np.add.reduceat(flags[idx].astype('i4'),st);ys=np.add.reduceat(labels[idx].astype('i4'),st)
    obs=np.add.reduceat((labels[idx]*flags[idx]).astype('i4'),st); valid=(counts>0)&(counts<ns);has=valid&(ys>0)
    expected=counts*ys/ns
    return dict(comparable_rows=int(ns[valid].sum()),covered_rows=int(counts[valid].sum()),comparable_groups=int(valid.sum()),positive_groups=int(has.sum()),covered_positives=int(obs[valid].sum()),all_positives=int(ys[valid].sum()),expected_under_random_buyer=float(expected[valid].sum()),excess=float((obs[valid]-expected[valid]).sum()))

def main():
    r,_,_,bs,_=baselines();f,i,y,t,u=[r[k].to_numpy() for k in ['feed_id','item_id','target','timestamp','user_id']]
    src=pl.read_parquet(SHARED/'query.parquet',columns=['wave']);flag=np.memmap(WORK/'scores.bin',mode='r',dtype='f4',shape=(len(src),2,7))[(src['wave']=='v').to_numpy(),:,1]>0
    start,size=groups(f);ln=np.repeat(size,size);rank,_,_=gains(bs['choice_release'],f,y,i);qty=np.searchsorted([5,10,30,60,120],rank);lens=np.searchsorted([50,119],ln)
    output={}
    for w,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        out={}
        for c,m in [('all',mask),('short',mask&(ln<=50))]:
            sel=np.flatnonzero(m);buyer=np.where(u[sel]>0,u[sel],-f[sel]-1);order=np.lexsort((f[sel],t[sel],buyer,i[sel]));item=i[sel][order];buyer=buyer[order];keep=np.r_[True,(item[1:]!=item[:-1])|(buyer[1:]!=buyer[:-1])];row=sel[order[keep]];item=i[row].astype('i8');res={}
            for k,key in [('listing',item),('listing_length_rank',(item*3+lens[row])*8+qty[row])]:
                res[k]={p:measure(key,flag[row,arm],y[row]) for arm,p in enumerate(['real','wrong_buyer'])}
            out[c]=res
        output[w]=out
    (HERE/'within-listing.json').write_text(json.dumps(output,indent=2)+'\n');print(output,flush=True)

if __name__=='__main__':main()
