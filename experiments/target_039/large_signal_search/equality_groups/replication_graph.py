"""Test transitive errors of unioning equalities learned exclusively in earlier production feeds."""
import json
import numpy as np
import polars as pl
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .replication import LOW,HIGH,WORK,HERE,CUT,collect,pairs


def key(a,b):
    return (a.astype(np.uint64)<<32)+b.astype(np.uint64)


def main():
    data,counts=collect()
    prior=data.filter(pl.col('timestamp')<CUT)
    users=prior['user_id'].unique()
    held=data.filter((pl.col('timestamp')>=CUT)&~pl.col('user_id').is_in(users.implode()))
    first=prior.filter(pl.col('value').is_between(LOW,HIGH,closed='none')).join(counts,on='value')
    right=first.select('feed_id','value',pl.col('item_id').alias('b'))
    equal=first.join(right,on=['feed_id','value']).filter(pl.col('item_id')<pl.col('b'))
    early=equal.group_by('item_id','b').agg(pl.col('user_id').n_unique().alias('votes'),pl.col('number_feeds').min().alias('rare'),
                   ((pl.col('number_feeds')<=3)&(pl.col('group_n')<=4)).any().alias('strict'))
    early=early.sort('item_id','b')
    ids=np.unique(np.r_[prior['item_id'].to_numpy(),held['item_id'].to_numpy()])
    inside=held.filter(pl.col('value').is_between(LOW,HIGH,closed='none'))
    later=pairs(inside).select('item_id','item_id2',(pl.col('value')==pl.col('value2')).alias('equal'))
    a,b,y=(later[k].to_numpy() for k in ['item_id','item_id2','equal'])
    k=key(a,b)
    n=len(ids)
    la,lb=np.searchsorted(ids,a),np.searchsorted(ids,b)
    out={'sampled_ids':n,'late_pairs':len(k),'baseline_late_equality':float(y.mean()),'graphs':{}}
    for label,expr in [('all',pl.lit(True)),('rare',pl.col('rare')==1),('rare_small',pl.col('strict')),('two_distinct_buyers',pl.col('votes')>=2)]:
        g=early.filter(expr)
        a,b=(g[x].to_numpy() for x in ['item_id','b'])
        map_a,map_b=np.searchsorted(ids,a),np.searchsorted(ids,b)
        mat=coo_matrix((np.ones(len(a),np.int8),(map_a,map_b)),shape=(n,n)).tocsr()
        nc,grp=connected_components(mat,directed=False)
        sizes=np.bincount(grp)
        grouped=int(sizes[sizes>=2].sum())
        direct_key=key(a,b)
        di=np.searchsorted(direct_key,k).clip(max=len(direct_key)-1)
        direct=direct_key[di]==k
        link=grp[la]==grp[lb]
        indirect=link&~direct
        big=grp[la]==sizes.argmax()
        out['graphs'][label]={'unique_training_edges':len(a),'linked_nodes':grouped,'largest_group':int(sizes.max()),
             'largest_share_of_linked':float(sizes.max()/grouped),'late_connected_pairs':int(link.sum()),
             'direct_later_precision':float(y[direct].mean()) if direct.any() else None,'direct_later_pairs':int(direct.sum()),
             'indirect_later_precision':float(y[indirect].mean()) if indirect.any() else None,'indirect_later_pairs':int(indirect.sum()),
             'indirect_largest_later_precision':float(y[big&indirect].mean()) if (big&indirect).any() else None,
             'indirect_largest_pairs':int((big&indirect).sum())}
        print(label,out['graphs'][label],flush=True)
    (HERE/'replication_graph.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    main()
