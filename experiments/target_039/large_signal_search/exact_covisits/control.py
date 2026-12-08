"""Assign distinct buyers matched by wave, recent category, history depth and length of slate."""
import numpy as np
import polars as pl
from .data import FILES,VFILES,KEY,WORK

def main():
    roster=pl.read_parquet(WORK/'queries.parquet')
    out=[]
    for name,files in [('h',FILES),('v',VFILES)]:
        m=roster.filter(pl.col('wave')==name)
        rows=(pl.scan_parquet(files).select(KEY,pl.col('history__category_id').list.first().fill_null(-1).alias('cat'),
                    pl.col('history__item_id').list.len().alias('h'),pl.col('item_id').list.len().alias('n'))
              .filter(pl.col(KEY).is_in(m[KEY].implode())).collect())
        part=m.join(rows,on=KEY,validate='1:1').sort('cat','h','n','timestamp','q')
        order=part['q'].to_numpy()
        # Adjacent profiles in a sorted stratum are similar; swapping neighbours is a bijection.
        dest=order.copy()
        even=len(dest)-(len(dest)%2)*3
        dest[:even:2]=order[1:even:2];dest[1:even:2]=order[:even:2]
        if even<len(dest):dest[even:]=np.roll(order[even:],1)
        mapping=part.with_columns(pl.Series('donor',dest))
        m2=mapping.select(pl.col('q').alias('donor'),pl.col('user_id').alias('other_uid'))
        u=mapping.join(m2,on='donor',validate='1:1')
        # Fix any repeated known buyer without changing the overall destination multiset.
        order=u['donor'].to_numpy().copy()
        ids=u['user_id'].to_numpy(); oth=u['other_uid'].to_numpy().copy()
        for j in np.flatnonzero((ids>0)&(ids==oth)):
            opts=np.flatnonzero((ids!=ids[j])&(oth!=ids[j])&(u['q'].to_numpy()!=order[j])&(order!=u['q'][j]))
            k=opts[np.abs(opts-j).argmin()]
            order[[j,k]]=order[[k,j]];oth[[j,k]]=oth[[k,j]]
        assert not ((ids>0)&(ids==oth)).any() and not (u['q'].to_numpy()==order).any()
        out.append(u.select('q').with_columns(pl.Series('donor',order)))
    model=pl.concat(out).sort('q')['donor'].to_numpy().astype('i4')
    assert len(np.unique(model))==len(model)
    model.tofile(WORK/'matched.bin')
if __name__=='__main__':main()
