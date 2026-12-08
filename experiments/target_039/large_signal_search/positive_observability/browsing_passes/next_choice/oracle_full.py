"""Measure the auxiliary oracle in the original contest denominator with the anchor retained."""
import json

import numpy as np

from .data import ARCHIVE, HERE, WORK, hash64
from ....target_guided_updates.evaluate import assess,compare,official_scorer


def attach(others,item,rank):
    return np.r_[others[:rank],item,others[rank:]]


def main():
    d=np.load(ARCHIVE)
    f,i,b,y,off=(d[k] for k in ('f','i','b','y','off'))
    signals=np.load(WORK/'val.npz')
    report=json.loads((HERE/'ranking.json').read_text())['observed']
    weight=report['scale']['common']*report['chosen']
    judge=official_scorer()
    results={}
    for subset in ('early','late'):
        menus=np.flatnonzero(d[subset])
        orders={k:[] for k in ('baseline','solely_rerank_rest','false_anchor_rerank_rest','move_known_A',
                               'move_A_and_rerank_rest','all_true_hint','all_false_hint')}
        used_multi=used_all=candidate_changes=0
        for m in menus:
            rr=np.arange(off[m],off[m+1])
            n=len(rr);local=np.arange(n)
            yy=y[rr];bb=b[rr];items=i[rr]
            initial=np.lexsort((items,yy,-bb))
            ranked={k:initial for k in orders}
            plus=local[yy>0];zeros=local[yy==0]
            assert len(plus)>0
            seedkey=hash64((np.uint64(f[rr[0]])<<np.uint64(32))+items[plus].astype('u8')+np.uint64(728239))
            a=plus[np.argmin(seedkey)]
            if len(zeros):
                false=zeros[np.lexsort((items[zeros],np.abs(bb[zeros].astype('f8')-bb[a])))[0]]
                ranked['all_true_hint']=attach(initial[initial!=a],a,0)
                ranked['all_false_hint']=attach(initial[initial!=false],false,0)
                used_all+=1
            if signals['valid'][m]:
                assert a+off[m]==signals['seed'][m] and len(plus)>=2
                rank=int(np.flatnonzero(initial==a)[0])
                for tag in ('observed_real','observed_real_fake'):
                    score=(bb.astype('f8')+weight*signals[tag][rr]).astype('f4')
                    reord=np.lexsort((items,yy,-score))
                    other=reord[reord!=a]
                    if tag=='observed_real':
                        ranked['solely_rerank_rest']=attach(other,a,rank)
                        ranked['move_A_and_rerank_rest']=attach(other,a,0)
                    else:
                        ranked['false_anchor_rerank_rest']=attach(other,a,rank)
                ranked['move_known_A']=attach(initial[initial!=a],a,0)
                candidate_changes+=int(np.any(ranked['solely_rerank_rest']!=initial))
                used_multi+=1
            for k,order in ranked.items():
                value=np.empty(n,'f4')
                value[order]=np.arange(n,0,-1,dtype='f4')
                orders[k].append(value)
        mask=np.repeat(d[subset],np.diff(off))
        ff,ii,yy=f[mask],i[mask],y[mask]
        ev={k:assess(np.concatenate(vals),ff,ii,yy,judge) for k,vals in orders.items()}
        original=assess(b[mask],ff,ii,yy,judge)
        np.testing.assert_array_equal(ev['baseline']['rank'],original['rank'])
        deltas={k:compare(v,original,yy) for k,v in ev.items() if k!='baseline'}
        a,bad=(deltas[k]['delta'] for k in ('all_true_hint','all_false_hint'))
        results[subset]=dict(feeds=len(menus),eligible_multi=used_multi,multi_feeds_changed=candidate_changes,
            eligible_all=used_all,base_ndcg=float(original['ndcg'].mean()),deltas=deltas,
            precision_needed_for_local_gain_of_public_gap=(.0172838991-bad)/(a-bad),
            break_even_precision_for_this_synthetic_mixture=-bad/(a-bad))
    (HERE/'oracle-full.json').write_text(json.dumps(results,indent=2)+'\n')
    print([(k,v['deltas']['solely_rerank_rest']['delta'],v['deltas']['move_known_A']['delta']) for k,v in results.items()])


if __name__=='__main__':
    main()
