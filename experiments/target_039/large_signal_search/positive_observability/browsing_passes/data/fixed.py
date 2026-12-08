"""Compare exactly the same unordered historical item pairs under both null orders."""
import numpy as np
from .pairs import NAMES,ORIGIN,name,labelled_order,write,hash64


def main():
    raw=np.load(ORIGIN/'recovered-zeros'/'occurrences.npy')
    code=raw[:,4].astype('i8')*(2**32)+raw[:,5]
    order=np.argsort(code);sorted_keys=code[order];assert np.all(np.diff(sorted_keys)>0)
    clocks={n:labelled_order(raw,n) for n in NAMES}
    p=dict(np.load(name('real','pairs')))
    def lookup(x):
        k=p['feed'].astype('i8')*(2**32)+x;ix=np.searchsorted(sorted_keys,k);np.testing.assert_array_equal(sorted_keys[ix],k)
        return order[ix]
    li=lookup(p['left_item']);ri=lookup(p['right_item']);follow=p['left_position']<p['right_position']
    uid=p['uid'];seed=hash64(p['feed'].astype('u8')*np.uint64(2**32)+np.minimum(p['left_item'],p['right_item']).astype('u8')+np.uint64(924399))
    agree={k:((h[li]>h[ri])==follow) for k,h in clocks.items()}
    assert np.array_equal(agree['real'],follow)
    result={}
    for w,scope in [('all',np.ones(len(uid),bool)),('early',p['split']==1),('late',p['split']==2)]:
        for horizon,t in [('1h',3600),('24h',86400),('all',2**31-1)]:
            take=np.flatnonzero(scope&(p['gap']<=t)&(p['left_target']==1)&(p['right_target']==1)&(p['left_event_slot']-p['right_event_slot']==1))
            by=take[np.lexsort((seed[take],uid[take]))];one=by[np.r_[True,np.diff(uid[by])!=0]]
            names={}
            for lab,ix in [('all_pairs',take),('one_per_buyer',one)]:
                names[lab]=dict(pairs=len(ix),source_users=len(np.unique(uid[ix])),forward={k:int(v[ix].sum()) for k,v in agree.items()},
                    source_higher_position_count=int(follow[ix].sum()))
            result[w+'_'+horizon]=names
    write('fixed-pairs',result)
    credit={}
    pp=p['left_target']!=p['right_target']
    coincident=(p['left_cat']==p['right_cat'])&(p['left_type']==p['right_type'])&(p['left_source']==p['right_source'])
    close=abs(p['left_position']-p['right_position'])<=10
    left_positive=p['left_target']==1
    tests={k:((h[li]>h[ri])==left_positive) for k,h in clocks.items()}
    tests['positive_logged_higher']=((p['left_position']<p['right_position'])==left_positive)
    for w,scope in [('all',np.ones(len(uid),bool)),('early',p['split']==1),('late',p['split']==2)]:
        for span,limit in [('1h',3600),('24h',86400),('all',2**31-1)]:
            for label,extra in [('projected',np.ones(len(uid),bool)),('raw_adjacent',p['left_event_slot']-p['right_event_slot']==1),('same_category_codes_position10',coincident&close)]:
                ix=np.flatnonzero(scope&(p['gap']<=limit)&pp&extra)
                ordered=ix[np.lexsort((seed[ix],uid[ix]))]
                one=ordered[np.r_[True,np.diff(uid[ordered])!=0]] if len(ordered) else ordered
                credit[w+'_'+span+'_'+label]={k:dict(rows=len(ii),positive_earlier={a:int(v[ii].sum()) for a,v in tests.items()}) for k,ii in [('all_pairs',ix),('one_per_buyer',one)]}
    # Reuse the independently locked conditional-choice menus, without selection by future order.
    for group in ('primary','same_event'):
        with np.load(ORIGIN/'recovered-zeros'/'credit'/group/'hold.npz') as d:
            feed=d['feed'];items=d['items'];idx=[]
            for c in range(2):
                k=feed.astype('i8')*(2**32)+items[:,c]
                idx.append(order[np.searchsorted(sorted_keys,k)])
            vals={k:int((h[idx[0]]>h[idx[1]]).sum()) for k,h in clocks.items()}
            vals['positive_logged_higher']=int((d['positions'][:,0]<d['positions'][:,1]).sum())
            credit['separate_frozen_'+group]=dict(rows=len(feed),positive_earlier=vals)
    write('credit-by-order',credit)
    print(result['late_24h'],credit['separate_frozen_primary'],credit['separate_frozen_same_event'],flush=True)
if __name__=='__main__':main()
