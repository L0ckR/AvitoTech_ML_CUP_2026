"""Get mask probabilities for earlier rows from held-out buyers using only positional occupancy."""
import numpy as np
import polars as pl
import lightgbm as lgb
from .extract import WORK,CUT


def main():
    with np.load(WORK/'raw.npz') as data:
        x,xn,feed=[data[k] for k in ('x','xn','feed')]
    gate=pl.read_parquet(WORK/'gate.parquet').with_columns((pl.col('uid').hash(seed=232156)%2).cast(pl.Int8).alias('fold'))
    i=np.argsort(feed);idx=i[np.searchsorted(feed[i],gate['feed'].to_numpy())];assert np.array_equal(feed[idx],gate['feed'].to_numpy())
    time=gate['time'].to_numpy();fold=gate['fold'].to_numpy();p=gate['shape'].to_numpy().copy()
    for k in (0,1):
        train=idx[(time<CUT)&(fold!=k)]; apply=(time<CUT)&(fold==k)
        tree=lgb.train(dict(objective='binary',num_leaves=15,num_threads=3,num_iterations=100,min_data_in_leaf=180,learning_rate=.065,verbosity=-1,deterministic=True,force_col_wise=True),lgb.Dataset(np.concatenate([x[train],xn[train]]),label=np.r_[np.ones(len(train)),np.zeros(len(train))]))
        p[apply]=tree.predict(x[idx[apply]],num_threads=3)
    gate.with_columns(pl.Series('shape',p)).write_parquet(WORK/'all-dates.parquet')

if __name__=='__main__':main()
