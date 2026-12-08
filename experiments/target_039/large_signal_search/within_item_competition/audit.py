"""Check native full-assortment features by direct NumPy computation from original raw slates."""
import json
import numpy as np
import polars as pl
from .dataset import WORK,HERE,STAGE,RAW_TRAIN,RAW_VAL,embeddings,FIELDS
from .swap import unit


def main():
    rng=np.random.default_rng(6626);beta=np.array(json.loads((HERE/'strength.json').read_text())['coef']);out={}
    for split,root,paths in [('source',RAW_TRAIN,sorted(json.loads((STAGE/'inventory.json').read_text()).values())),('val',RAW_VAL,sorted((RAW_VAL/'impressions').glob('*.parquet')))]:
        mem=embeddings(root);ncheck=0;errors=[]
        for j in rng.choice(len(paths),4,replace=False):
            ds=pl.read_parquet(WORK/split/f'{j:03}.parquet').sample(n=64,seed=8832);feed=ds['feed_id'].unique();raw=pl.scan_parquet(paths[j]).filter(pl.col('feed_id').is_in(feed.implode())).select('feed_id','user_embedding','item_id','category_id','item_id__embedding_idx',*FIELDS).collect()
            src={r['feed_id']:r for r in raw.iter_rows(named=True)}
            for r in ds.iter_rows(named=True):
                a=src[r['feed_id']];q=np.array(a['item_id']);k=np.flatnonzero(q==r['item_id'])[0];iv=np.array(a['item_id__embedding_idx']);cat=np.array(a['category_id']);v=unit(mem[iv.clip(0)].astype('f4'));v[iv<0]=0;u=unit(np.asarray(a['user_embedding'],'f4'));z=np.nan_to_num(np.column_stack([a[f] for f in FIELDS]),nan=0.)
                strength=beta[0]+z@beta[1:6]+beta[6]*(v@u);flags=(q!=q[k])&(cat==cat[k])&(iv>=0)&(iv[k]>=0);sim=(v@v[k])[flags];near=sim.max() if len(sim) else -1;errors.extend([abs(near-r['nearest_cos']),abs(strength[k]-r['utility'])]);assert sum(round(np.expm1(r[f'logn{n}'])) for n in range(4))==flags.sum();ncheck+=1
        assert max(errors)<1e-5;out[split]=dict(random_rows=ncheck,max_abs_error=float(max(errors)))
    (HERE/'raw-audit.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
