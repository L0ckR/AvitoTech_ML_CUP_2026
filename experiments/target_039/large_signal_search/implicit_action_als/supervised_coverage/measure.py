"""Count independent pre-validation positive buyers per exact candidate. No training or test labels."""
from pathlib import Path
import hashlib
import json

import numpy as np

from evaluate import ranking_metrics
from ...sequential_transducer.data import ROOT


HERE=Path(__file__).resolve().parent
PRIOR=Path('/tmp/avito-paired-response-transfer/audit/prep.npz')
PUBLIC_CUTOFF=1790497920
THRESHOLDS=(1,2,5)


def arrays(split,k,name):
    return np.load(ROOT/split/f'{k:03d}'/(name+'.npy'),mmap_mode='r')


def count_source():
    banned=np.unique(np.concatenate([arrays(s,k,'uid') for s in ('val','test') for k in range(64)]))
    banned=banned[banned>0]
    blocks=[];before=after=all_feeds=0; latest=0
    for k in range(512):
        target=arrays('train',k,'target'); positive=np.flatnonzero(target>0)
        before+=len(positive)
        uid=arrays('train',k,'uid'); iid=arrays('train',k,'iid')[positive]
        off=arrays('train',k,'offset')
        person=uid[np.searchsorted(off[1:],positive,side='right')]
        keep=(person>0)&(iid>0)&~np.isin(person,banned)
        joined=(iid[keep].astype('i8')<<32) | person[keep].astype('i8')
        blocks.append(np.unique(joined));after+=int(keep.sum());all_feeds+=len(uid)
        latest=max(latest,int(arrays('train',k,'timestamp').max()))
    pairs=np.unique(np.concatenate(blocks))
    item,buyers=np.unique((pairs>>32).astype('i4'),return_counts=True)
    info=dict(shards=len(blocks),source_feeds=all_feeds,all_positive_candidate_rows=before,
              known_non_valtest_positive_candidate_rows=after,unique_buyer_item_pairs=len(pairs),
              unique_positive_listings=len(item),source_last_timestamp=latest,
              excluded_known_valtest_buyer_ids=len(banned),
              supported_distinct_items={k:int((buyers>=k).sum()) for k in THRESHOLDS},
              positive_buyer_item_digest=hashlib.sha256(pairs.tobytes()).hexdigest())
    assert before==5446872 and all_feeds==3151208
    assert latest<min(int(arrays(s,k,'timestamp').min()) for s in ('val','test') for k in range(64))
    return item,buyers,info


def counts(ids,item,degree):
    j=np.searchsorted(item,ids).clip(0,len(item)-1)
    return np.where(item[j]==ids,degree[j],0)


def support(n,keep):
    st=np.r_[0,n.cumsum()[:-1]];hc=np.add.reduceat(keep.astype(int),st)
    return dict(rows=int(keep.sum()),fraction_rows=float(keep.mean()),feeds=int((hc>0).sum()),
                fraction_feeds=float((hc>0).mean()))


def evaluate_wave(mask,d,index,degree):
    ids,feed,b,y=[d[k][mask] for k in ('i','f','b','y')]
    u,st,n=np.unique(feed,return_index=True,return_counts=True)
    assert np.array_equal(st,np.r_[0,n.cumsum()[:-1]])
    po=np.add.reduceat(y.astype(int),st)
    rank=np.arange(len(y))-np.repeat(st,n);disc=1/np.log2(rank+2)
    idcg=np.r_[0,np.cumsum(1/np.log2(np.arange(n.max())+2))][po]
    assert (idcg>0).all()
    def nd(order):
        return np.add.reduceat(y[order]*disc,st)/idcg
    base_order=np.lexsort((ids,y,-b,feed))
    base=nd(base_order); placed=np.empty(len(y),int);placed[base_order]=rank+1
    result=dict(feeds=len(st),candidates=len(y),positives=int(y.sum()),incumbent=float(base.mean()),thresholds={})
    nr=counts(ids,index,degree)
    for k in THRESHOLDS:
        ok=nr>=k
        priority=np.where(ok,np.where(y>0,0,2),1)
        order=np.lexsort((ids,y,-b,priority,feed))
        new=nd(order);assert np.all(new>=base-1e-12)
        oracle_score=np.where(ok,np.where(y>0,b.max()+1,b.min()-1),b).astype('f4')
        audited=ranking_metrics(feed,y,oracle_score)['ndcg']
        np.testing.assert_allclose(new.mean(),audited,rtol=0,atol=1e-12)
        report=support(n,ok)
        report.update(positives=int(y[ok].sum()),fraction_positives=float(y[ok].sum()/y.sum()),
                      supported_positive_rank_gt30=int((ok&(y>0)&(placed>30)).sum()),
                      oracle_ndcg=float(new.mean()),oracle_delta=float((new-base).mean()))
        result['thresholds'][k]=report
    return result


def main():
    item,degree,stats=count_source()
    with np.load(PRIOR) as z:
        d={k:z[k] for k in ('f','i','b','y','t')}
    masks={'early':(d['t']>1790110848)&(d['t']<=1790233728),'late':d['t']>1790233728}
    report={tag:evaluate_wave(mask,d,item,degree) for tag,mask in masks.items()}
    np.testing.assert_allclose([report['early']['incumbent'],report['late']['incumbent']],
                               [.3836177174603258,.3829634213681394],atol=1e-12,rtol=0)
    sizes=[];ii=[]
    for k in range(64):
        tm=arrays('test',k,'timestamp');sel=tm<=PUBLIC_CUTOFF
        sz=arrays('test',k,'size');sizes.append(sz[sel])
        ii.append(arrays('test',k,'iid')[np.repeat(sel,sz)])
    n=np.concatenate(sizes);ii=np.concatenate(ii);assert len(n)==8580 and n.sum()==len(ii)
    nr=counts(ii,item,degree)
    report['public']=dict(feeds=len(n),candidates=len(ii),cutoff=PUBLIC_CUTOFF,
                          thresholds={k:support(n,nr>=k) for k in THRESHOLDS})
    output=dict(source=stats,coverage=report,
                interpretation='The oracle only applies to exact previously chosen IDs. Uncovered ID order is kept; graph propagation may score additional IDs.')
    (HERE/'results.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output),flush=True)


if __name__=='__main__':main()
