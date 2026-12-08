"""Audit temporal isolation and exact-item choice scores on the source distribution."""
import argparse
import hashlib
import json
import numpy as np
from .crossed_menus import CUTOFF,HERE,WORK,mix,seen_buyers


def load(name):
    return np.load(WORK / (name+'.npy'),mmap_mode='r')


def hash_array(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def prepare():
    ctx,uid,timestamp,pos,neg = [load(k) for k in ('ctx','uid','time','pos','neg')]
    early,banned=seen_buyers()
    assert (uid>0).all() and not np.isin(uid,banned).any()
    former=np.isin(uid,early)
    before=timestamp<CUTOFF
    assert former[before].all()
    fit=before[ctx]
    hold=np.flatnonzero(((~before)&(~former))[ctx])
    assert not np.intersect1d(uid[ctx[fit]],uid[ctx[hold]]).size
    packed=(pos[fit].astype('u8')<<np.uint64(32))|uid[ctx[fit]].astype('u8')
    items,counts=np.unique((np.unique(packed)>>np.uint64(32)).astype('i4'),return_counts=True)
    def count(ids):
        j=np.minimum(np.searchsorted(items,ids), len(items)-1)
        return np.where(items[j]==ids,counts[j],0).astype('i4')
    pos_degree=count(pos[hold]);neg_degree=count(neg[hold]); common=np.minimum(pos_degree,neg_degree)
    index=np.unique(np.r_[pos[fit],neg[fit]])
    seen_both=np.isin(pos[hold],index)&np.isin(neg[hold],index)
    print('fit, held, buyers',fit.sum(),len(hold),len(np.unique(uid[ctx[hold]])),flush=True)
    audit=dict(cutoff=CUTOFF,raw_early_known_source_buyers=len(early),excluded_known_valtest_buyers=len(banned),
               fit_rows=int(fit.sum()),fit_buyers=int(len(np.unique(uid[ctx[fit]]))),
               fit_last=int(timestamp[ctx[fit]].max()),hold_first=int(timestamp[ctx[hold]].min()),
               all_late_rows=int((~before[ctx]).sum()),held_rows=len(hold),held_feeds=len(np.unique(ctx[hold])),
               held_buyers=len(np.unique(uid[ctx[hold]])),fit_holdbuyer_overlap=0,
               rows_both_ever_in_choices=int(seen_both.sum()),rows_both_prior_positives=int((common>=1).sum()),rows_both_two_or_more=int((common>=2).sum()),
               raw_early_uid_sha256=hash_array(early),held_index_sha256=hash_array(hold.astype('i8')),
               identical_positive_and_negative_ids_in_held=int((pos[hold]==neg[hold]).sum()),dataset_sha256=hashlib.sha256((WORK/'dataset.json').read_bytes()).hexdigest())
    assert audit['identical_positive_and_negative_ids_in_held']==0
    np.savez(WORK/'audited-source-index.npz',row=hold,dp=pos_degree,dn=neg_degree,seen_both=seen_both)
    (HERE/'source-roster.json').write_text(json.dumps(audit,indent=2)+'\n')


def compare(margins, rows):
    actions={k:np.sign(d[rows]) for k,d in margins.items()}
    out={'rows':len(rows),'scores':{},'paired':{}}
    for key,v in actions.items():
        correct,wrong,tie=[int(np.sum(v==w)) for w in (1,-1,0)]
        out['scores'][key]=dict(correct=correct,wrong=wrong,ties=tie,
                                accuracy=(correct+.5*tie)/len(v) if len(v) else None)
    for tag in ['popularity','pop_plus_sham','personal','sham']:
        candidate='personal' if tag=='sham' else 'pop_plus_personal'
        a=actions[candidate];b=actions[tag];g=(a-b)/2
        out['paired'][candidate+'_vs_'+tag]=dict(corrected=int(((a>0)&(b<0)).sum()),broke=int(((a<0)&(b>0)).sum()),
             earlier_tie_resolved_correct=int(((a>0)&(b==0)).sum()),earlier_tie_resolved_wrong=int(((a<0)&(b==0)).sum()),
             formerly_correct_now_tie=int(((a==0)&(b>0)).sum()),formerly_wrong_now_tie=int(((a==0)&(b<0)).sum()),
             accuracy_difference=float(g.mean()) if len(g) else None)
    return out


def preference_rows(choices,who,priority):
    ids=np.flatnonzero(choices);order=np.lexsort((priority[ids],who[ids]));ids=ids[order]
    if not len(ids):return ids
    return ids[np.r_[True,who[ids][1:]!=who[ids][:-1]]]


def evaluate():
    with np.load(WORK/'audited-source-index.npz') as veri, np.load(WORK/'source-holdout.npz') as inputs:
        given=inputs['row']; order=np.argsort(given,kind='stable');row=given[order]
        assert np.array_equal(row,veri['row']),('source holdout rows differ',len(row),len(veri['row']))
        dp,ds,db=[inputs[k][order].astype('f8') for k in ('dp','ds','db')]
        assert np.isfinite(np.column_stack([dp,ds,db])).all()
        p,n=veri['dp'],veri['dn']; minimum=np.minimum(p,n);maximum=np.maximum(p,n)
        masks={'all':np.ones(len(row),bool),'both_observed_as_alternatives':veri['seen_both'],
               'neither_prior_positive':maximum==0,'both_prior_positive':minimum>=1,'both_two_prior_positives':minimum>=2,
               'both_one_or_more_within_2x':(minimum>=1)&(maximum<=2*minimum),
               'both_two_or_more_within_2x':(minimum>=2)&(maximum<=2*minimum),
               'same_nonzero_number':(minimum>=1)&(minimum==maximum)}
    who=load('uid')[load('ctx')[row]];priority=mix(row); ip=load('ipos')[row];ine=load('ineg')[row]; assert ((np.abs(ip-ine)>0)&(np.abs(ip-ine)<=10)).all()
    margins={'popularity':db,'personal':dp,'sham':ds,'pop_plus_personal':db+dp,'pop_plus_sham':db+ds,
             'earlier_displayed':ine.astype('i4')-ip,'more_early_choosers':p.astype('i4')-n}
    out={}
    for k,choose in masks.items():
        r=preference_rows(choose,who,priority)
        out[k]={'all_encounters':compare(margins,np.flatnonzero(choose)),'one_per_buyer':compare(margins,r),
                'one_per_buyer_index_sha256':hash_array(row[r])}
    d=dict(input_sha256=hashlib.sha256((WORK/'source-holdout.npz').read_bytes()).hexdigest(),
           roster_sha256=hashlib.sha256((HERE/'source-roster.json').read_bytes()).hexdigest(),strata=out)
    (HERE/'source-holdout.json').write_text(json.dumps(d,indent=2)+'\n')
    for k in ('all','both_one_or_more_within_2x','both_two_or_more_within_2x','same_nonzero_number'):
        v=out[k]['one_per_buyer']; print(k,v['rows'],{key:r['accuracy'] for key,r in v['scores'].items()},flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--score',action='store_true');args=parser.parse_args()
    if args.score:evaluate()
    else:prepare()
