"""Freeze identical source comparisons and their true and placebo transport weights for r02."""
import json
from pathlib import Path
import numpy as np
import polars as pl
from scipy.special import expit
from .run import HERE,WORK,load,pairs,differences,permute
from ..choice_expert.evaluate import components


def main():
    info=json.loads((HERE/'sources.json').read_text())
    src,a,z=load('production')
    f,i,t,p,y=[src[k].to_numpy() for k in ('feed_id','item_id','timestamp','pos','target')]
    st,n=components(f)
    t1,t2=np.sort(t[st])[[len(st)//3,len(st)*5//6]]
    pair=pairs(src,(t>=t1)&(t<t2),71112)
    l,r,m,sz=pair
    x=differences(src,a,z,pair)
    ps=expit(x@np.array(info['src']));pt=expit(x@np.array(info['randomized']))
    w=(pt/ps).clip(.25,4)
    sh=permute(w,np.minimum((ps*20).astype('i4'),19),np.searchsorted([23,50,119],sz),np.random.default_rng(703991))
    np.testing.assert_allclose(info['ratio_quantiles'],np.quantile(w,[0,.1,.5,.9,.99,1]))
    np.testing.assert_array_equal(f[l],f[r])
    assert (y[l]==1).all() and (y[r]==0).all() and (i[l]!=i[r]).all()
    first=np.repeat(st,n)
    d=pl.DataFrame(dict(feed_id=f[l],positive_id=i[l],negative_id=i[r],positive_pos=p[l],negative_pos=p[r],
        positive_sorted_slot=(l-first[l]).astype('i4'),negative_sorted_slot=(r-first[r]).astype('i4'),
        pair_mass=m.astype('f4'),true_weight=w.astype('f4'),shuffled_weight=sh.astype('f4')))
    target=WORK/'r02-pairs.parquet';tmp=target.with_suffix('.partial');d.write_parquet(tmp,compression='zstd');tmp.replace(target)
    print(target,len(d),d['feed_id'].n_unique(),flush=True)


if __name__=='__main__':main()
