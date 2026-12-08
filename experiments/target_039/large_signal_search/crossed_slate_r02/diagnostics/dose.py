"""How many balanced, buyer-disjoint source comparisons survive prospective exposure rules?"""
import json

import numpy as np

from .position import HERE,TRAJ,TAGS,feed_depths,fetch,subsets,save


def main():
    last,end=feed_depths();ro={t:np.load(TRAJ/t/'roster.npy',mmap_mode='r') for t in TAGS[:2]};masks={}
    for t in ro:
        pos,depth,maximum=fetch(t,last,end,None);masks[t]=subsets(pos,depth,maximum)
    out={};rng=np.random.default_rng(51373)
    for tag in ('negative_above_nonedge_positive_both','third_positive_below_both_in_both','both_third_positives_and_near'):
        rows={k:v[masks[k][tag]] for k,v in ro.items()};people={k:v[:,4:6].ravel() for k,v in rows.items()}
        # The original constructor used each buyer once per stratum; processing cross first maximizes the attained balanced count.
        assert all(len(np.unique(a))==len(a) for a in people.values());common=len(np.intersect1d(*people.values()));same=rows['early-same'];diff=rows['early-diff'];
        free=~np.isin(same[:,4:6],people['early-diff']).any(1);q=min(len(diff),int(free.sum()));a=rng.choice(np.flatnonzero(free),q,replace=False);b=rng.choice(len(diff),q,replace=False)
        joined=np.vstack([same[a],diff[b]]);assert len(np.unique(joined[:,4:6]))==4*q
        out[tag]=dict(same=len(same),different=len(diff),shared_buyers_between_strata=common,buyer_disjoint_equal_mass_achievable_per_stratum=q,balanced_comparisons=2*q,
                      interpretation='attained by taking different-category rows first and then removing all intersecting same-category rows; when q=len(diff) this equals maximum at fixed equal allocation')
    save('dose.json',out);print(out)

if __name__=='__main__':main()
