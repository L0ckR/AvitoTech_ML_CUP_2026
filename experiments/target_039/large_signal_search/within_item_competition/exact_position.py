"""Repeat the item-held-fixed diagnosis for identical integer source positions."""
import json
import numpy as np
import polars as pl
from scipy.stats import binomtest
from .dataset import WORK,HERE,hashed
from .match import candidates,CUT
from .witness import matrices,fit,edge_stat


def main():
    d=pl.read_parquet(str(WORK/'source/*.parquet'));t=d['timestamp'].to_numpy();u=d['user_id'].to_numpy();late=t>=CUT;early=(~late)&(~np.isin(u,np.unique(u[late])));eligible=np.ones(len(d),bool)
    train=candidates(d,early,eligible,273008,exact_slot=True);test=candidates(d,late,eligible,273008,exact_slot=True);ix=np.unique(np.r_[train.ravel(),test.ravel()]);train,test=np.searchsorted(ix,train),np.searchsorted(ix,test);d=d[ix];b,c,high=matrices(d);fold=(hashed(d['item_id'].to_numpy())>>5)%2
    l,r=test.T;pos=d['pos'].to_numpy();assert np.all(pos[l]==pos[r]);sc={k:np.empty(len(l)) for k in ('base','real','control','competition_only')}
    for k in (0,1):
        tri=train[fold[train[:,0]]!=k];use=fold[l]==k;db=b[l[use]]-b[r[use]];dc=c[l[use]]-c[r[use]]
        for arm in ('base','real','control'):
            w=fit(b,c,tri,arm,k+5739);z=db@w[:b.shape[1]]
            if arm!='base':z+=dc@w[b.shape[1]:]
            sc[arm][use]=z
            if arm=='real':sc['competition_only'][use]=dc@w[b.shape[1]:]
    discord=high[l]!=high[r];n=int(discord.sum());win=int((~high[l[discord]]).sum());out=dict(fit_pairs=len(train),held_pairs=len(test),maximum_slot_difference=0,strong_competitor_enters_or_exits=n,positive_without_strong_rival=win,sign_p=binomtest(win,n,.5).pvalue,witness={k:edge_stat(v) for k,v in sc.items()});(HERE/'exact-position.json').write_text(json.dumps(out,indent=2)+'\n');print(out)

if __name__=='__main__':main()
