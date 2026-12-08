"""Independent set intersections and expected witness counts from the archived posting lists."""
import json
import numpy as np
from .stage import WORK,HERE,OUT,FRESH,a


def main():
    folder=OUT["val"]
    src=a(WORK,"features-val")
    labels=a(WORK,"future-val")
    future=a(WORK,"future")
    active=a(WORK,"old_active").astype(bool)
    old=[a(folder,k) for k in ("indptr","docs")]
    fresh=[a(FRESH/"val",k) for k in ("indptr","docs")]
    hp,hist,ip,cand=[a(folder,k) for k in ("hist_off","history","query_off","query_item")]
    depth,code,sham=[a(WORK,k) for k in ("depth","cell","sham")]
    grouping=[depth,(code//32)*4+depth,code*4+depth,(sham//32)*4+depth,sham*4+depth]
    totals=[np.bincount(c[active],minlength=int(c.max())+1) for c in grouping]
    def postings(graph,item):
        ptr,docs=graph
        return docs[ptr[item]:ptr[item+1]] if item>=0 else np.empty(0,"i4")
    hits=0
    n=0
    err=0.
    rng=np.random.default_rng(60121)
    tested=0
    for g in rng.choice(len(ip)-1,104,replace=False):
        hs=set(hist[hp[g]:hp[g+1]].tolist())-{-1}
        old_map={}
        new_map={}
        for h in hs:
            indices=postings(old,h)
            old_map[h]=set(indices[active[indices]].tolist())
            new_map[h]=set(postings(fresh,h).tolist())
        any_old=set().union(*old_map.values())
        rare_old=set().union(*(v for v in old_map.values() if len(v)<=32))
        ratios=[]
        for cl,den in zip(grouping,totals):
            subsets=[np.bincount(cl[np.array(sorted(v),dtype="i4")],minlength=len(den))/np.maximum(1,den) for v in (any_old,rare_old)]
            ratios.append(subsets)
        rows=np.arange(ip[g],ip[g+1])
        sample=rng.choice(rows,min(11,len(rows)),replace=False)
        for row in sample:
            v=cand[row]
            docs=postings(old,v)
            docs=docs[active[docs]]
            if v<0:continue
            m=set(docs.tolist())
            relevant=set().union(*(val for h,val in old_map.items() if h!=v))
            label_hits={int(future[j]) for j in set(postings(fresh,v)).intersection(set().union(*(val for h,val in new_map.items() if h!=v)))}
            expected=[len(any_old),len(rare_old),len(hs),len(rows),len(m),int(v in hs),len(m & relevant)]
            np.testing.assert_array_equal(expected,src[row,:7])
            correct=np.array([int(k in label_hits) for k in (0,1)])
            np.testing.assert_array_equal(correct,labels[row])
            hits+=correct.any()
            for z,(cl,r) in enumerate(zip(grouping,ratios)):
                for j,ratio in enumerate(r):
                    err=max(err,abs(ratio[cl[docs]].sum()-src[row,8+z*2+j]))
            n+=1
        tested+=1
    assert err<2e-4
    record=dict(sampled_feeds=tested,checked_candidate_rows=n,checked_future_positives=int(hits),
                max_abs_expected_count_difference=float(err),all_direct_counts_exact=True,disjoint_future_flags_exact=True)
    (HERE/"audit.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__=="__main__":
    main()
