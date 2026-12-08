"""Check self-only hits by explicit Python set intersection on actual test buyers."""
import json
import numpy as np

from .features import HERE,OUT


def main():
    path=OUT['test']
    uid,ex,ip,hp,query,history,ptr,docs=(np.load(path/(k+'.npy'),mmap_mode='r') for k in
        ['doc_uid','excluded_doc','query_off','hist_off','query_item','history','indptr','docs'])
    raw=np.fromfile(path/'flags.bin',dtype='u1').reshape(-1,2)
    rows=np.arange(len(raw));feeds=np.repeat(np.arange(len(ex)),np.diff(ip));own=ex[feeds]>=0
    lost=raw[:,0]!=raw[:,1];rng=np.random.default_rng(22963)
    sample=np.r_[rows[lost],rng.choice(rows[own&~lost&(raw[:,0]>0)],200,False),rng.choice(rows[own&~lost&(raw[:,0]==0)],200,False),
                 rng.choice(rows[~own&(raw[:,0]>0)],100,False),rng.choice(rows[~own&(raw[:,0]==0)],100,False)]
    assert len(np.unique(sample))==len(sample)
    mismatches=0;only_current=0
    for i in sample:
        q=feeds[i];term=query[i]
        histories=history[hp[q]:hp[q+1]]
        history_buyers=set()
        for h in histories[histories!=term]:
            history_buyers.update(uid[docs[ptr[h]:ptr[h+1]]].tolist())
        candidate_buyers=set(uid[docs[ptr[term]:ptr[term+1]]].tolist()) if term>=0 else set()
        actual=candidate_buyers&history_buyers
        exclude={int(uid[ex[q]])} if ex[q]>=0 else set()
        pred=(int(bool(actual-exclude)),int(bool(actual)))
        mismatches+=int(pred!=tuple(raw[i].tolist()))
        only_current+=int(bool(actual) and not bool(actual-exclude))
    assert not mismatches and only_current==int(lost.sum())
    result={'real_test_candidate_rows_checked':len(sample),'self_only_checked':only_current,
            'other_supported_overlapping_buyer_controls':200,'unsupported_overlapping_buyer_controls':200,
            'supported_unseen_buyer_controls':100,'unsupported_unseen_buyer_controls':100,
            'mismatches':mismatches,'method':'Explicit intersections of raw donor buyer ID sets for every distinct personal historical ID other than the candidate, followed by subtraction of current buyer ID.'}
    (HERE/'test-self-check.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__=='__main__':main()
