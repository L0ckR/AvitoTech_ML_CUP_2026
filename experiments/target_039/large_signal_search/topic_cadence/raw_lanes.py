"""Direct raw slot replay. Compare topic recurrence while preserving measured feature regimes."""
import json
import numpy as np
import polars as pl
from .data import HERE, RAW_TRAIN, Codebook, WIDTH
from ..shared_assortment.stage import FILES

def main():
    rng=np.random.default_rng(1883601);book=Codebook(RAW_TRAIN);total={}
    names=['item_id__embedding_idx','category_id','pos','f1','f2','f3','f5']
    feeds=0
    for path in FILES[5::16]:
        raw=pl.read_parquet(path,columns=['feed_id',*names])
        table=raw.explode(names).sort('feed_id','pos');f=table['feed_id'].to_numpy();p=table['pos'].to_numpy()
        node=book.nodes(table['item_id__embedding_idx'],table['category_id'])
        flags=np.zeros(len(f),'i4')
        for j,(k,v) in enumerate([('f1',1/56),('f2',0),('f3',1/62),('f5',0)]):
            flags|=((np.abs(table[k].to_numpy()-v)<2e-7).astype('i4')<<j)
        band=f.astype('i8')*512+p//WIDTH
        assert p.max()//WIDTH<512
        # Three randomizations: shuffle all tuples, or only their topics within fixed band and signature.
        shuffle=np.lexsort((rng.random(len(p)),band))
        key=band*16+flags;order=np.argsort(key,kind='stable')
        mix=np.empty(len(f),int);mix[order]=np.lexsort((rng.random(len(f)),key))
        assert np.array_equal(key,key[mix])
        feeds+=len(raw)
        for shift in (1,2):
            use=(band[shift:]==band[:-shift])&(p[shift:]-p[:-shift]==shift)
            for condition in ('all','different_feature_regime'):
                for shuffled,zz,regime in [('observed',node,flags),('shuffled_tuples',node[shuffle],flags[shuffle]),('retained_regimes',node[mix],flags)]:
                    m=use&(zz[shift:]>=0)&(zz[:-shift]>=0)
                    eq=(regime[shift:]==regime[:-shift])
                    if condition!='all':m&=~eq
                    a=total.setdefault(f'{shift}_{condition}_{shuffled}',np.zeros(3,'i8'))
                    a+=np.array([m.sum(),eq[m].sum(),np.sum(m&(zz[shift:]==zz[:-shift]))])
    summary={'shards':len(FILES[5::16]),'feeds':feeds,'comparisons':{k:{'pairs':int(a[0]),'same_regime':float(a[1]/a[0]),'same_topic':float(a[2]/a[0])} for k,a in total.items()}}
    (HERE/'raw.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary,flush=True)
if __name__=='__main__':main()
