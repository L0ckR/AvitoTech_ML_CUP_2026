"""Independent invariants for the actual candidate graphs and source-token assignments."""
import json
from pathlib import Path
import numpy as np
import torch
from .competition.forward import neighbors, permute_vertices
from .source_token.train import quotas
from ...position_permutation.refit import train as native

HERE=Path(__file__).resolve().parent


def main():
    rng=np.random.default_rng(166)
    state=native.load_state(666)
    d=native.prepare_validation(state)[0]
    roster=rng.choice(len(d),72,replace=False)
    ca=np.diff(d.offsets)
    hist=np.diff(d.history_offsets)
    same_count=total_edges=count_source=0
    for j in roster:
        sl=slice(d.offsets[j],d.offsets[j+1])
        item=d.keys['item_id'].to_numpy()[sl]
        cat=d.category.numpy()[sl]
        emb=d.items.numpy()[sl]
        graphs,dense=neighbors(item,cat,emb)
        reorder=rng.permutation(len(cat))
        inv=np.argsort(reorder)
        gs,ds=neighbors(item[reorder],cat[reorder],emb[reorder])
        np.testing.assert_array_equal(dense,ds[inv])
        n=len(item)
        adj=[]
        for g,agg in zip(graphs,gs):
            a=np.zeros((n,n),bool);a[np.arange(n)[:,None],g]=True
            b=np.zeros((n,n),bool);b[np.arange(n)[:,None],agg]=True
            np.testing.assert_array_equal(a,b[inv][:,inv])
            assert a.diagonal().all() and np.all(a.sum(1)==min(8,n))
            adj.append(a)
        for a in adj[1:3]:
            for c in np.unique(cat):
                ix=np.where(cat==c)[0]
                for h in np.unique(cat):
                    hix=np.where(cat==h)[0]
                    assert a[np.ix_(ix,hix)].sum()==adj[0][np.ix_(ix,hix)].sum()
                np.testing.assert_array_equal(np.sort(a.sum(0)[ix]),np.sort(adj[0].sum(0)[ix]))
        same_count+=int((adj[0]&adj[1]).sum())
        total_edges+=int(adj[0].sum())
        sl=slice(d.history_offsets[j],d.history_offsets[j+1])
        source=d.history_codes['source'][sl].tolist()
        types=d.history_codes['type'][sl].tolist()
        # Add deliberate padding; labels of both mapping groups must be preserved
        # in every block, including incomplete final blocks.
        S=torch.tensor([source+[0]*17],dtype=torch.long)
        T=torch.tensor([types+[0]*17],dtype=torch.long)
        padding=torch.arange(S.shape[1])[None,:]>=len(source)
        v,sh=quotas(S,T,padding,torch.arange(128)%3!=0,torch.tensor([int(j)]))
        for a in range(0,len(source)+17,16):
            assert v[:,a:a+16].sort().values.equal(sh[:,a:a+16].sort().values)
        assert not v[padding].any() and not sh[padding].any()
        assert int((v>0).sum())==source.count(0)
        count_source+=source.count(0)
    out=dict(feeds=len(roster),raw_candidates=int(ca[roster].sum()),raw_history=int(hist[roster].sum()),valid_source_zero=count_source,
             allowed_edges=total_edges,shared_edges_in_first_within_category_control=same_count,
             graph_permutation_equivariant=True,self_edges=True,per_category_degrees_and_counts=True,
             source_pair_count_matched_in_each_block=True,padding_excluded=True)
    (HERE/'audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out)


if __name__=='__main__':main()
