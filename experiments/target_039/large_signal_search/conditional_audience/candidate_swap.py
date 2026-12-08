"""How much of cross-person choice accuracy survives replacing the offered listing?"""
import json
import polars as pl
import numpy as np
from .data import WORK,HERE,RAW_TRAIN,embeddings
from .fit import train,features,unit
def main():
    df=pl.read_parquet(WORK/'pairs.parquet');u=np.load(WORK/'buyers.npy',mmap_mode='r');table=embeddings(RAW_TRAIN)
    mask=df['split'].to_numpy()=='early'
    def arrays(d):
        a,b=[unit(u[d[k].to_numpy()]) for k in ['positive','negative']]
        x=unit(table[d['ix'].to_numpy()]);return a-b,features(x,d['category_id'].to_numpy())
    d0,x0=arrays(df.filter(pl.Series(mask)));w=train(x0,d0)
    hold=df.filter(pl.Series(~mask));d,x=arrays(hold);cat=hold['category_id'].to_numpy();i=hold['item_id'].to_numpy()
    def acc(pred):return float(np.mean((pred>0)+.5*(pred==0)))
    g=x@w;means=np.stack([g[cat==c].mean(0) if (cat==c).any() else np.zeros(g.shape[1]) for c in range(int(cat.max())+1)])
    score=lambda g:np.einsum('ij,ij->i',g,d)
    orig=score(g);base=score(means[cat])
    rng=np.random.default_rng(84504);accs=[];diff=[]
    for _ in range(12):
        pick=np.arange(len(i))
        for c in np.unique(cat):
            which=np.flatnonzero(cat==c);wh=rng.permutation(which);pick[wh]=np.roll(wh,1)
        accs.append(acc(score(g[pick])));diff.append(float((i[pick]!=i).mean()))
    out=dict(pairs=len(hold),correct_item=acc(orig),within_category_swap=accs,distinct_item_fraction=diff,category_mean=acc(base),
             item_minus_category=acc(orig-base),buyer_intercept_alone=acc(d@g.mean(0)),cosine=acc(score(x[:,:128])))
    (HERE/'candidate-swap.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n');print(out,flush=True)
if __name__=='__main__':main()
