"""Poststratify by feed length alone, check two rankings, and report the public weights."""
import json
from pathlib import Path
import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
PER = HERE.parents[1]/'position_permutation/refit/gate120/per_feed.parquet'


def main():
    val = pl.read_parquet(PER)
    test = pl.scan_parquet('/tmp/avito-ml-cup-2026/neural-raw/test/impressions/*.parquet').select(
        'timestamp','feed_id',pl.col('item_id').list.len().alias('size')).collect()
    data = json.loads((HERE/'transport.json').read_text())
    public = test.filter(pl.col('timestamp')<=data['public_cutoff'])
    reported = {'r02':.37060255264364106,'temporal_gate':.3715796696}
    fixed_edges = [0,8,13,18,24,32,41,51,64,81,100,120,151,181,221,281,351,100000]
    labels = np.digitize(val['size'].to_numpy(),fixed_edges)
    pub_labels = np.digitize(public['size'].to_numpy(),fixed_edges)
    table = []
    for b in sorted(set(pub_labels)|set(labels)):
        mask = labels==b
        weight = (pub_labels==b).mean()
        assert mask.any()
        table.append(dict(lo=fixed_edges[b-1],hi=fixed_edges[b]-1,val=int(mask.sum()),public=int((pub_labels==b).sum()),
            public_weight=weight,val_weight=mask.mean(),**{k:val[k].to_numpy()[mask].mean() for k in reported}))
    result={}
    for k,obs in reported.items():
        transported=sum(row['public_weight']*row[k] for row in table)
        result[k]=dict(val=val[k].mean(),estimated_public=transported,reported_public=obs,
                       estimated_shift=transported-val[k].mean(),actual_gap=obs-val[k].mean())
    broader = []
    for l,r in ((0,24),(24,51),(51,120),(120,100000)):
        use=[row for row in table if l<=row['lo']<r]
        val_w=sum(row['val_weight'] for row in use)
        pub_w=sum(row['public_weight'] for row in use)
        broader.append(dict(lo=l,hi=r-1,val_weight=val_w,public_weight=pub_w,
              composition_contribution=sum((row['public_weight']-row['val_weight'])*(row['temporal_gate']-val['temporal_gate'].mean()) for row in use),
              current_val_ndcg=sum(row['val_weight']*row['temporal_gate'] for row in use)/val_w))
    cohorts = {'public':public, 'private':test.filter(pl.col('timestamp')>data['public_cutoff']),'all_test':test,
               'random_30pct':test.sort(pl.col('feed_id').hash(seed=413)).head(len(public)),
               'last_same_n':test.sort('timestamp','feed_id',descending=True).head(len(public))}
    sensitivity={}
    for name,f in cohorts.items():
        curves={}
        for method,edges in {'four':[0,24,51,120,100000], 'fixed17':fixed_edges,
              'source_quantile12':np.unique(np.r_[0,np.quantile(val['size'].to_numpy(),np.arange(1,12)/12),100000]),
              'source_quantile32':np.unique(np.r_[0,np.quantile(val['size'].to_numpy(),np.arange(1,32)/32),100000])}.items():
            vbin=np.digitize(val['size'].to_numpy(),edges); tbin=np.digitize(f['size'].to_numpy(),edges)
            va=np.bincount(vbin,minlength=len(edges)); te=np.bincount(tbin,minlength=len(edges))
            assert not np.any((va==0)&(te>0))
            w=te[vbin]/va[vbin]*len(val)/len(f)
            curves[method]={'ess':float(w.sum()**2/(w@w)), **{k:np.average(val[k].to_numpy(),weights=w) for k in reported}}
        sensitivity[name]=dict(n=len(f),mean_length=f['size'].mean(),estimates=curves)
    ordered=test.group_by('timestamp').len().sort('timestamp').with_columns(pl.col('len').cum_sum().alias('cum'))
    boundary=ordered.sort((pl.col('cum')-.3*len(test)).abs()).head(3).sort('timestamp').to_dicts()
    print(result,broader)
    (HERE/'lengths.json').write_text(json.dumps(dict(models=result,broader=broader,bins=table,
         near_30pct=boundary,cohorts=sensitivity),indent=2)+'\n')


if __name__ == '__main__':
    main()
