"""Response-outcome adaptation data on strictly disjoint pretraining identifier folds."""
import ctypes
import json
import os

import numpy as np
from ..transfer.stage import GOLD,BUYER,WORK as TRANSFER
from ..stage import BANK,WORK as CONTEXT,CUT,QUERY,onefile
from ...target_guided_updates.evaluate import digest
from .stage import HERE,WORK,RECORD,TAGS,TRAJ
from .score import ptr


def write_npz(path,**values):
    temp=path.with_suffix('.partial.npz');np.savez(temp,**values);os.replace(temp,path)


def export():
    ids=onefile(WORK,'terms')
    full=np.fromfile(WORK/'full-matched.bin','i4').reshape(-1,7)
    tt=onefile(BANK,'source-timestamp');uid=onefile(BANK,'source-uid')
    term=full[:,0];positive=full[:,1];negative=full[:,2:]
    all_events=np.memmap(WORK/'events.bin',mode='r',dtype=RECORD)
    all_pos=all_events[all_events['y']==1]
    key=(all_pos['term'].astype('u8')<<32)|all_pos['doc'].astype('u8')
    case_key=(term.astype('u8')<<32)|positive.astype('u8')
    sort=np.argsort(key);case_rows=sort[np.searchsorted(key[sort],case_key)]
    np.testing.assert_array_equal(key[case_rows],case_key)
    write_npz(WORK/'all-cases.npz',item=ids[term],cat=all_pos['cat'][case_rows],selected_doc=positive,pass_docs=negative,
              selected_ts=tt[positive],pass_ts=np.where(negative>=0,tt[negative],-1))

    allowed=onefile(TRANSFER,'allowed');idx=onefile(TRANSFER,'item-row');cats=onefile(TRANSFER,'category')
    item_search=onefile(QUERY,'terms')
    target=np.searchsorted(item_search,ids).clip(max=len(item_search)-1)
    valid=(item_search[target]==ids)&(idx[target]>=0)
    row=np.where(valid,idx[target],-1);cat=np.where(valid,cats[target],-1)
    known=onefile(CONTEXT,'donor-vector');state=onefile(CONTEXT,'donor-state')
    valid_doc=allowed&np.any(known,axis=1)&np.any(state,axis=1)
    held_uid=np.unique(np.concatenate([onefile(TRAJ/t,'roster')[:,4:6].ravel() for t in TAGS]))
    assert not np.isin(uid[valid_doc],held_uid).any() and np.max(tt[valid_doc])<CUT
    prior=tt[all_events['doc']]<CUT
    valid_user=valid_doc[all_events['doc']]
    pitem=((ids.astype('u8')*GOLD)>>np.uint64(61))==0
    puser=((uid.astype('u8')*BUYER)>>np.uint64(61))==0
    pre=np.load(WORK/'profiles-early.npz')
    freq=np.searchsorted([3,15,63,255],pre['shown'])
    reverse=onefile(WORK.parent/'avito-identity-resolution','train-row-id')
    np.testing.assert_array_equal(ids[valid],reverse[row[valid]])
    source_sets={role:[onefile(BANK,role+'-ptr'),onefile(BANK,role+'-doc')] for role in ['shown','demand']}
    for offsets,docs in source_sets.values():
        boundaries=np.zeros(len(docs),'?')
        boundaries[offsets[:-1][np.diff(offsets)>0]]=True
        assert np.all((docs[1:]>docs[:-1])|boundaries[1:])
    profiles={}
    def registered(raw,people):
        key=target[raw]
        for off,docs in source_sets.values():
            d=docs[off[key]:off[key+1]]
            if not len(d):continue
            ix=np.searchsorted(d,people)
            if np.any((ix<len(d))&(d[ix.clip(max=len(d)-1)]==people)):return True
        return False
    rng=np.random.default_rng(481726)
    lib=ctypes.CDLL(str(WORK/'kernels.so'))
    P=ctypes.c_void_p;lib.match.argtypes=[P,ctypes.c_longlong,P,P,ctypes.c_int,ctypes.c_char_p];lib.match.restype=ctypes.c_longlong
    result={}
    for name,is_hold in [('train',False),('hold',True)]:
        # Rematch AFTER excluding all disallowed rows; held outcomes cannot reserve a scarce control.
        events=all_events[prior&valid_user&(puser[all_events['doc']]==is_hold)]
        permitted=(valid&(pitem==is_hold)).astype('u1')
        file=WORK/f'adapt-{name}.bin';n=lib.match(ptr(events),len(events),ptr(tt),ptr(permitted),CUT,str(file).encode())
        rr=np.fromfile(file,'i4').reshape(-1,7);assert n==len(rr)
        available=np.unique(rr[:,0]);groups={};allcat={}
        for v in np.unique(cat[available]):
            group=available[cat[available]==v];allcat[int(v)]=group
            for f in np.unique(freq[group]):groups[int(v),int(f)]=group[freq[group]==f]
        refs=np.full(len(rr),-1,'i4');alternate=0
        for j,r in enumerate(rr):
            focus=r[0];people=r[1:][r[1:]>=0]
            for same_bin,g in [(True,groups[int(cat[focus]),int(freq[focus])]),(False,allcat[int(cat[focus])])]:
                if len(g)<2:continue
                for _ in range(16):
                    other=int(g[rng.integers(len(g))])
                    if other!=focus and not registered(other,people):
                        refs[j]=other;alternate+=int(not same_bin);break
                if refs[j]>=0:break
        keep=refs>=0;rr,refs=rr[keep],refs[keep]
        focal=rr[:,0];selected=rr[:,1];skips=rr[:,2:]
        sign=np.ones(len(rr),'i1')
        for c in np.unique(cat[focal]):
            for k in range(1,6):
                cells=np.flatnonzero((cat[focal]==c)&((skips>=0).sum(1)==k))
                if len(cells):sign[rng.choice(cells,len(cells)//2,replace=False)]=-1
        docs=np.unique(np.r_[selected,skips[skips>=0]])
        assert np.all(puser[docs]==is_hold) and np.all(pitem[focal]==is_hold) and np.all(pitem[refs]==is_hold)
        assert np.all(cat[focal]==cat[refs]) and np.all(ids[focal]!=ids[refs]) and np.all(valid_doc[docs])
        dest=WORK/f'transfer-{name}.npz'
        write_npz(dest,item=ids[focal],refitem=ids[refs],iidx=row[focal],refidx=row[refs],cat=cat[focal].astype('i1'),
                  selected_doc=selected,pass_docs=skips,selected_ts=tt[selected],
                  pass_ts=np.where(skips>=0,tt[skips],-1),sign=sign)
        profiles[name]=(np.r_[ids[focal],ids[refs]],uid[docs])
        result[name]=dict(path=str(dest),sha256=digest(dest),cases=len(rr),valid_skips=int((skips>=0).sum()),
                          distinct_items=len(np.unique(ids[focal])),distinct_references=len(np.unique(ids[refs])),
                          distinct_users=len(docs),max_source_timestamp=int(tt[docs].max()),cutoff_utc=CUT,
                          alternative_frequency_bucket=alternate,skipped_without_reference=int((~keep).sum()),
                          reversed_sham_cases=int((sign<0).sum()),overlap_with_late_source_buyers=int(np.isin(uid[docs],held_uid).sum()))
        print(name,result[name],flush=True)
    assert not np.intersect1d(profiles['train'][0],profiles['hold'][0]).size
    assert not np.intersect1d(profiles['train'][1],profiles['hold'][1]).size
    result['all_cases']=dict(path=str(WORK/'all-cases.npz'),sha256=digest(WORK/'all-cases.npz'),cases=len(full),
                             cut_only_applies_to_transfer_files=True)
    result['cross_fold_user_overlap']=0;result['cross_fold_focal_or_reference_item_overlap']=0
    (HERE/'adaptation-data.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':export()
