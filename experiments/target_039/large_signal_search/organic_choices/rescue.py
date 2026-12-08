"""Count novel deep positives retrieved on failed slates and price one perfect recovery per feed."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from .evaluate import baselines, read_verified, WORK
from ..choice_expert.evaluate import KEYS, FIT_END, TUNE_END, components

HERE=Path(__file__).resolve().parent


def main():
    raw,_,_,base,_=baselines()
    y,f,item,t=(raw[k].to_numpy() for k in ('target','feed_id','item_id','timestamp'))
    full=read_verified(WORK/'predictions.parquet',raw)
    origin=pl.read_parquet(WORK/'origin-scores.parquet').sort('feed_id','item_id')
    assert origin.select(KEYS).cast(raw.select(KEYS).schema).equals(raw.select(KEYS))
    starts,n=components(f)
    discounts=1./np.log2(np.arange(n.max())+2.)
    idcg=np.r_[0,np.cumsum(discounts)][np.add.reduceat(y,starts).astype(int)]
    def rank(scores):
        order=np.lexsort((item,y,-scores.astype('f4'),f))
        ranks=np.empty(len(order),np.int32)
        ranks[order]=np.arange(len(order))-np.repeat(starts,n)+1
        return ranks
    ref=rank(base['choice_release'])
    absent=np.minimum.reduceat(np.where(y==1,ref,n.max()+1),starts)>10
    masks={k:rank(score)<=10 for k,score in dict(**full,origin=origin['real'].to_numpy(),
              shuffled_origin=origin['shuffled'].to_numpy()).items()}
    masks['real_only_vs_cosine']=masks['real']&~masks['raw']
    masks['any_new_vs_cosine']=(masks['real']|masks['origin'])&~masks['raw']
    masks['both_shuffled_vs_cosine']=(masks['shuffled']|masks['shuffled_origin'])&~masks['raw']
    out={}
    for name,flag in [('early',(t[starts]>FIT_END)&(t[starts]<=TUNE_END)),('late',t[starts]>TUNE_END)]:
        res={}
        for tag,p in masks.items():
            proposed=(y==1)&p&(ref>10)
            # When there are several eligible positives use the deepest one. Sending it to #1
            # swaps it with the known negative there and maximizes the corresponding gain.
            deepest=np.maximum.reduceat(np.where(proposed,ref,0),starts)
            ok=absent&(deepest>0)&flag
            d=np.zeros(len(n))
            d[ok]=(1.-discounts[deepest[ok]-1])/idcg[ok]
            res[tag]={'recoverable_feeds':int(ok.sum()),'eligible_positive_items':int(proposed[np.repeat(absent&flag,n)].sum()),
                      'oracle_gain_one_per_feed':float(d[flag].mean())}
        out[name]={'feeds':int(flag.sum()),'empty_baseline_top10':int((absent&flag).sum()),'results':res}
    (HERE/'rescue.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)


if __name__=='__main__': main()
