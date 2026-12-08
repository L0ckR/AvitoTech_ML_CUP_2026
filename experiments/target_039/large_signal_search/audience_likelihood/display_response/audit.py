"""Independently verify case/control depth, geometry, identity and kernel scores."""
import json

import numpy as np
import polars as pl

from ...sequential_transducer.stage import inventory
from ..extract import query_context
from ..stage import BANK, CUT, WORK as CONTEXT
from ..transfer.stage import WORK as TRANSFER,GOLD,BUYER
from .stage import WORK, HERE, QUERY, onefile


def main():
    train=inventory('train');terms=onefile(WORK,'terms');source=onefile(BANK,'source-feed')
    source_user=onefile(BANK,'source-uid');source_time=onefile(BANK,'source-timestamp')
    pairs=np.fromfile(WORK/'full-matched.bin','i4').reshape(-1,7)
    key=(pairs[:,0].astype('u8')<<32)|pairs[:,1].astype('u8')
    assert len(np.unique(key))==len(key)
    neg=pairs[:,2:];good=neg>=0
    k=(np.broadcast_to(pairs[:,0,None],neg.shape)[good].astype('u8')<<32)|neg[good].astype('u8')
    assert len(np.unique(k))==len(k) and not np.intersect1d(key,k).size
    sub=pairs[np.linspace(0,len(pairs)-1,40,dtype=int)]
    docs=np.unique(sub[:,1:][sub[:,1:]>=0])
    wanted={int(f):int(d) for f,d in zip(source[docs],docs)};raw={}
    from ...sequential_transducer.data import ROOT
    for i,path in sorted(train.items()):
        f=onefile(ROOT/'train'/f'{i:03d}','feed')
        wanted_keys=wanted.keys()&set(f.tolist())
        if wanted_keys:
            df=pl.read_parquet(path,columns=['feed_id','user_id','timestamp','pos','target','item_id','category_id'])
            for r in df.filter(pl.col('feed_id').is_in(list(wanted_keys))).iter_rows(named=True):
                d=wanted[r['feed_id']]
                assert (source_user[d],source_time[d])==(r['user_id'],r['timestamp'])
                raw[d]=r
    assert set(raw)==set(docs)
    n_control=0;num_last_positive_cases=0
    for row in sub:
        shown=[]
        for j,d in enumerate(row[1:]):
            if d<0:continue
            z=raw[d];ids=np.array(z['item_id']);idx,=np.flatnonzero(ids==terms[row[0]])
            y=np.array(z['target']);p=np.array(z['pos']);edge=p.max()
            g=(p>0)&(p<edge)&((edge>=30)|(p!=edge-2))
            assert g[idx] and y[idx]==int(j==0)
            if j:
                n_control+=1
                assert np.any(g&(y>0)&(p>p[idx])&(ids!=terms[row[0]]))
            elif not np.any(g&(y>0)&(p>p[idx])):num_last_positive_cases+=1
            shown.append((d,p[idx],len(ids),z['category_id'][idx]))
        d,p,length,cat=shown[0]
        for ref,pos,size,c in shown[1:]:
            assert ref!=d and cat==c and abs(p-pos)<=min(8,max(2,(p+5)//10))
            assert abs(source_time[ref]-source_time[d])<=172800 and abs(np.log((length+10.)/(size+10.)))<=np.log(1.5)+1e-12,(ref,d,source_time[ref]-source_time[d],length,size)
    # Check 40 nonempty exact mixtures directly from the bank's published compact coordinates.
    values=np.load(WORK/'val.npz');keys=pl.read_parquet(QUERY/'witness.parquet',columns=['feed_id','item_id'])
    supported=np.flatnonzero(values['count']>0);rows=supported[np.linspace(0,len(supported)-1,40,dtype=int)]
    ids=keys['item_id'].to_numpy()[rows];feeds=keys['feed_id'].to_numpy()[rows]
    targets,groups=np.unique(feeds,return_inverse=True)
    users,states,_,_=query_context('val',targets)
    su,sh=onefile(CONTEXT,'donor-vector'),onefile(CONTEXT,'donor-state')
    errors=[]
    count=np.bincount(pairs[:,0],minlength=len(terms));off=np.r_[0,count.cumsum()]
    for r,i,g in zip(rows,ids,groups):
        j=np.searchsorted(terms,i);a=pairs[off[j]:off[j+1]]
        def sim(d):return np.exp(1.5*(su[d].astype('f8')@users[g]+sh[d].astype('f8')@states[g])/127**2)
        neg=sum(sim(x[x>=0]).mean() for x in a[:,2:])
        ref=np.log((4+sim(a[:,1]).sum())/(4+neg))
        errors.append(abs(ref-values['real'][r]))
    assert max(errors)<2e-6
    result=dict(cases_all=len(pairs),distinct_nonreused_controls=len(k),raw_sample_complete_cases=len(sub),
                raw_sample_controls=n_control,raw_sample_cases_without_a_deeper_nonedge_positive=num_last_positive_cases,
                raw_records_checked=len(raw),score_replays=len(errors),max_absolute_score_error=max(errors))
    if (WORK/'transfer-hold.npz').is_file():
        summary={}
        pretrain=np.load(TRANSFER/'hold.npz')
        pretrain_hold_items=np.unique(np.r_[pretrain['item'],pretrain['refitem']])
        pretrain_hold_docs=np.unique(np.r_[pretrain['d_doc'],pretrain['e_doc']])
        terms=onefile(QUERY,'terms')
        postings={k:(onefile(BANK,k+'-ptr'),onefile(BANK,k+'-doc')) for k in ['demand','shown']}
        for role in ('train','hold'):
            with np.load(WORK/f'transfer-{role}.npz') as z:
                hold=role=='hold';kept=z['pass_docs']>=0;people=np.r_[z['selected_doc'],z['pass_docs'][kept]]
                items=np.r_[z['item'],z['refitem']]
                assert np.all((((items.astype('u8')*GOLD)>>np.uint64(61))==0)==hold)
                assert np.all((((source_user[people].astype('u8')*BUYER)>>np.uint64(61))==0)==hold)
                assert np.all(source_time[people]<CUT)
                if not hold:
                    assert not np.intersect1d(items,pretrain_hold_items).size
                    assert not np.intersect1d(people,pretrain_hold_docs).size
                verify=0
                for n in np.linspace(0,len(z['item'])-1,min(96,len(z['item'])),dtype=int):
                    term=np.searchsorted(terms,z['refitem'][n])
                    rr=np.r_[z['selected_doc'][n],z['pass_docs'][n,kept[n]]]
                    for ip,dd in postings.values():
                        assert not np.isin(rr,dd[ip[term]:ip[term+1]]).any()
                    verify+=1
                summary[role]=dict(max_source_timestamp=int(source_time[people].max()),reference_membership_rechecked=verify,
                                   unique_buyers=int(np.unique(source_user[people]).size))
        result['adaptation']=summary
    (HERE/'audit.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
