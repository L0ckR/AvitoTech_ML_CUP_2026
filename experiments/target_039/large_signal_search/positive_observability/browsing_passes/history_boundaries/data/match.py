"""Match proven between-impression edges to observed same-impression edges without official labels."""
from collections import defaultdict

import numpy as np

from .stage import WORK,HERE,save,write
from ...data.pairs import hash64


def matching(b,w):
    # Exact ordered category/type/source for both events. Null cells keep chronology.
    def fields(d):
        return np.column_stack([d[k].astype('i4') for k in ('left_cat','right_cat','left_type','left_source','right_type','right_source')])
    a,c=fields(b),fields(w)
    by_buyer=defaultdict(list); cells=[defaultdict(list) for _ in range(5)]
    options=[(0,1,2,3,4,5),(2,3,4,5),(0,1),(2,4),()]
    for j,(uid,period,row) in enumerate(zip(w['uid'],w['split'],c)):
        by_buyer[(int(uid),int(period))].append(j)
        for bucket,cols in zip(cells,options):
            bucket[(int(period),*(int(row[k]) for k in cols))].append(j)
    n=len(a)
    hashed=hash64(b['s0'].astype('u8')*np.uint64(2**32)+b['s1'].astype('u8')+195811)
    rng=np.random.default_rng(270051)
    # Fix rotations before matching to avoid favouring the first shard or a control outcome.
    for bucket in cells:
        for key,rows in bucket.items():
            bucket[key]=rng.permutation(rows)
    out={'between_row':np.arange(n,dtype='i4')}
    direct=np.full(n,-1,'i4'); other=direct.copy(); fallback_level=direct.copy()
    direct_disjoint=direct.copy(); fit_other=direct.copy(); fit_level=direct.copy()

    for i in range(n):
        uid,period=int(b['uid'][i]),int(b['split'][i])
        local=np.asarray(by_buyer.get((uid,period),()),dtype='i4')
        if len(local):
            match=(c[local]==a[i])
            cats=match[:,:2].all(1)
            codes=match[:,2:].all(1)
            recent=np.abs(w['left_event_slot'][local]-b['left_event_slot'][i])
            shared_menu=np.isin(w['s1'][local],[b['s0'][i],b['s1'][i]])
            key=hash64(w['s1'][local].astype('u8')*np.uint64(2**32)+w['left_item'][local].astype('u8')+hashed[i])
            rank=np.lexsort((key,recent,~shared_menu,-match.sum(axis=1),~cats,~codes,~(cats&codes)))
            direct[i]=local[rank[0]]
            ordered=local[rank]; ends=(b['left_item'][i],b['right_item'][i])
            disjoint=~(np.isin(w['left_item'][ordered],ends)|np.isin(w['right_item'][ordered],ends))
            if disjoint.any():direct_disjoint[i]=ordered[disjoint][0]
        for source_period,output,level in [(period,other,fallback_level),(1,fit_other,fit_level)]:
            for h,(bucket,cols) in enumerate(zip(cells,options)):
                pool=bucket.get((source_period,*(int(a[i,k]) for k in cols)),())
                if not len(pool):continue
                start=int(hashed[i])%len(pool)
                for rotate in range(len(pool)):
                    j=pool[(start+rotate)%len(pool)]
                    if w['uid'][j]!=uid:
                        output[i]=j;level[i]=h;break
                if output[i]>=0:break
    out['within_same_uid']=direct;out['within_other_uid']=other;out['other_match_level']=fallback_level
    out['within_same_uid_disjoint']=direct_disjoint
    out['within_fit_other_uid']=fit_other;out['fit_other_match_level']=fit_level
    out['within_row']=np.where(direct>=0,direct,other)
    for label,indices in [('matched',out['within_row']),('same_uid',direct),('other_uid',other),
                          ('same_uid_disjoint',direct_disjoint),('fit_other_uid',fit_other)]:
        ok=indices>=0;j=np.maximum(indices,0);mt=(a==c[j])
        out[label+'_both_categories']=ok&mt[:,:2].all(1);out[label+'_both_codes']=ok&mt[:,2:].all(1)
        out[label+'_same_buyer']=ok&(b['uid']==w['uid'][j])
        out[label+'_shares_positive_id']=ok&((b['left_item']==w['left_item'][j])|(b['left_item']==w['right_item'][j])|
                                             (b['right_item']==w['left_item'][j])|(b['right_item']==w['right_item'][j]))
        out[label+'_same_observing_snapshot']=ok&(b['s2']==w['s2'][j])
        expected=1 if label=='fit_other_uid' else b['split'][ok]
        assert (w['split'][j[ok]]==expected).all()
    return out


def main():
    b=dict(np.load(WORK/'between.npz'));w=dict(np.load(WORK/'within.npz'))
    out=matching(b,w);save(WORK/'matches.npz',**out)
    report={}
    for name,sel in [('all',np.ones(len(b['uid']),bool)),('early',b['split']==1),('unseen_late',b['split']==2)]:
        for group,scope in [('all',sel),('exclusive',sel & b['exclusive'])]:
            row={}
            for tag,k in [('matched','within_row'),('same_uid','within_same_uid'),('other_uid','within_other_uid'),
                          ('same_uid_disjoint','within_same_uid_disjoint'),('fit_other_uid','within_fit_other_uid')]:
                m=scope&(out[k]>=0); cats=out[tag+'_both_categories'];codes=out[tag+'_both_codes']
                row[tag]=dict(pairs=int(m.sum()),buyers=len(np.unique(b['uid'][m])),distinct_controls=len(np.unique(out[k][m])),
                       exact_categories=int((m&cats).sum()),exact_type_source=int((m&codes).sum()),both=int((m&cats&codes).sum()),
                       distinct_endpoints=int((m&~out[tag+'_shares_positive_id']).sum()),
                       matched_all_disjoint_endpoints=int((m&cats&codes&~out[tag+'_shares_positive_id']).sum()))
            report[name+'_'+group]=row
    write(HERE/'matches.json',report);print(report['early_exclusive'],report['unseen_late_exclusive'],flush=True)
if __name__=='__main__':main()
