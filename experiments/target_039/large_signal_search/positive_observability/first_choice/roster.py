"""Identify the part of observed first action distinct from the physically uppermost original positive."""
import json
from pathlib import Path
import numpy as np

from ..data.stage import WORK as ORIGIN,load_shard
from ...input_information.sequence_negatives.assess import hash64


HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-observed-first-choice')
C=('part','menu','feed','uid','split','size','count','first','ordinary','top','terminal','matched','match_code','match_cat',
   'match_pos_gap','ordinal','top_pos','first_pos','shuffled','future_type','future_source','gap','strict')


def write(k,v):(HERE/(k+'.json')).write_text(json.dumps(v,indent=2,allow_nan=False,default=lambda x:x.item())+'\n')


def main():
    WORK.mkdir(exist_ok=True)
    obs=np.load(ORIGIN/'recovered-zeros'/'occurrences.npy')
    chosen=np.load('/tmp/avito-slate-state-distribution/first.npz')['index'];chosen=chosen[obs[chosen,16]>0]
    # The one per-buyer selection uses only observable identifiers, independent of other positives.
    h=hash64(obs[chosen,4].astype('u8')+np.uint64(713553))
    order=chosen[np.lexsort((h,obs[chosen,3]))]
    sel=np.sort(order[np.r_[True,obs[order[1:],3]!=obs[order[:-1],3]]])
    z=obs[sel]; assert np.array_equal(np.bincount(z[:,16])[1:],[138231,11110])
    out=np.zeros((len(sel),len(C)),'i4');positive_slots=[]; off=[0]
    for p in range(512):
        a,b=np.searchsorted(obs[:,0],[p,p+1]);l,h=np.searchsorted(z[:,0],[p,p+1])
        if l==h:continue
        offsets,yy,pos,cat=load_shard(p,('offset','target','pos','cat'))
        native_type=np.full(len(yy),-1,'i2'); qs=obs[a:b];native_type[offsets[qs[:,1]]+qs[:,2]]=(qs[:,13]*256+qs[:,14]).astype('i2')
        for j in range(l,h):
            part,menu,first,uid,feed,item,c,hit,p0,last,t,gap,slot,kind,src,strict,split=z[j]
            st,en=offsets[menu:menu+2];rows=np.flatnonzero(yy[st:en]);rows=rows[np.argsort(pos[st+rows],kind='stable')]
            assert first in rows and first>=0 and pos[st+first]==p0
            n=len(rows);k=int(np.searchsorted(pos[st+rows],p0));assert rows[k]==first
            alternative=rows[rows!=first]
            if len(alternative):
                code_match=native_type[st+alternative]==kind*256+src
                cat_match=cat[st+alternative]==c;distance=np.abs(pos[st+alternative]-p0)
                # Match exact observed codes first, followed by category and original positive depth.
                order=np.lexsort((alternative,distance,~cat_match,~code_match));q=order[0]
                match,cm,cc,diff=alternative[q],code_match[q],cat_match[q],distance[q]
            else:match,cm,cc,diff=first,False,False,0
            ordinary=rows[int(hash64(np.array([feed+139351],dtype='u8'))[0])%n]
            out[j]=[p,menu,feed,uid,split,en-st,n,first,ordinary,rows[0],rows[-1],match,cm,cc,diff,k,pos[st+rows[0]],p0,
                    -1,kind,src,gap,strict]
            positive_slots.extend(rows);off.append(len(positive_slots))
    q={k:out[:,j].copy() for j,k in enumerate(C)}
    ps=np.array(positive_slots,'i4');off=np.asarray(off,'i4')
    # Reassign the positive ordinal, matching the actual K exactly, as well as size and top positive depth.
    # Cases whose control remains identical are kept in training to preserve the original source distribution.
    rng=np.random.default_rng(826139)
    strata=np.column_stack((q['split'],q['count'],np.digitize(q['size'],(51,120)),
                            np.digitize(q['top_pos'],(1,3,10,30))))
    by=np.lexsort(strata.T[::-1]);cuts=np.r_[0,1+np.flatnonzero(np.any(strata[by[1:]]!=strata[by[:-1]],axis=1)),len(by)]
    donor=np.arange(len(by))
    for st,en in zip(cuts[:-1],cuts[1:]):
        ix=rng.permutation(by[st:en]);donor[ix]=np.roll(ix,1)
    assert np.array_equal(strata,strata[donor])
    q['shuffled']=ps[off[:-1]+q['ordinal'][donor]]
    np.savez(WORK/'roster.npz',**q,occurrence_index=sel,positive_slots=ps,positive_offset=off,placebo_donor=donor)
    report={}
    for split,label in [(1,'early'),(2,'new_late')]:
        m=q['split']==split
        report[label]={'menus':int(m.sum()),'candidate_rows':int(q['size'][m].sum()),'multi_positive':int((m&(q['count']>1)).sum()),
          'first_is_top':int((m&(q['first']==q['top'])).sum()),'first_is_terminal':int((m&(q['first']==q['terminal'])).sum()),
          'first_is_top_multi':int((m&(q['count']>1)&(q['first']==q['top'])).sum()),
          'first_is_terminal_multi':int((m&(q['count']>1)&(q['first']==q['terminal'])).sum()),
          'ordinary_diff':int((m&(q['first']!=q['ordinary'])).sum()),'shuffled_ordinal_diff':int((m&(q['first']!=q['shuffled'])).sum()),
          'alternative_same_code':int((m&(q['match_code']!=0)).sum()),
          'alternative_same_code_cat':int((m&(q['match_code']!=0)&(q['match_cat']!=0)).sum()),
          'alternative_same_code_cat_pos10':int((m&(q['match_code']!=0)&(q['match_cat']!=0)&(q['match_pos_gap']<=10)).sum()),
          'first_not_top_same_code_cat_pos10':int((m&(q['first']!=q['top'])&(q['match_code']!=0)&(q['match_cat']!=0)&(q['match_pos_gap']<=10)).sum())}
    write('identification',report);print(report,flush=True)
if __name__=='__main__':main()
