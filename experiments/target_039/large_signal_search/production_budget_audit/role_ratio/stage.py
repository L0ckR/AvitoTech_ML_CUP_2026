"""Source-only catalog profiles and exactly UID-disjoint eight-shard replicates."""
import json
from pathlib import Path
import numpy as np
from ...sequential_transducer.data import ROOT
from ..stage import WORK as BUDGET

WORK=Path('/tmp/avito-role-ratio')
HERE=Path(__file__).resolve().parent
PANELS=json.loads((HERE.parent/'panels.json').read_text())['panels']
Q=Path('/tmp/avito-catalog-comparisons-agent/groups.npz')

def ar(p,k):return np.load(p/(k+'.npy'),mmap_mode='r')
def save(k,v):(HERE/(k+'.json')).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def main():
    WORK.mkdir(exist_ok=True);terms=ar(BUDGET/'val','terms');allterms=ar(BUDGET,'terms')
    # Published category for the evaluated ID is static. Never use holdout f4/f5 or targets to build cells.
    q=np.load(Q);iid=q['i'];cc=q['cat']
    ids,first,rev=np.unique(iid,return_index=True,return_inverse=True)
    assert np.array_equal(ids,terms)
    category=cc[first].copy()
    diff=np.unique(rev[category[rev]!=cc]);category[diff]=0
    lut=np.full(int(max(terms.max()+1,112000000)),-1,'i4');lut[terms]=np.arange(len(terms),dtype='i4')
    ai=np.searchsorted(allterms,terms);idx=np.full(len(allterms),-1,'i4');idx[ai]=np.arange(len(terms),dtype='i4')
    banned=ar(BUDGET,'excluded');reject=np.zeros(2500001,bool);reject[0]=True;reject[banned]=True
    shards={j:g for g,panel in enumerate(PANELS) for j in panel};assert len(shards)==64
    assign=np.full(len(reject),-1,'i1');npre=0
    # Predeclared random order removes systematic privilege of the original eight.
    for g in np.random.default_rng(678127).permutation(8):
        u=np.unique(np.concatenate([ar(ROOT/'train'/f'{j:03d}','uid') for j in PANELS[g]]))
        u=u[~reject[u]];free=(assign[u]<0);npre+=len(u);assign[u[free]]=g
    expected=ar(BUDGET,'terms')
    V=np.zeros(len(terms),'i8');sum4=np.zeros(len(terms));sum5=sum4.copy()
    obs4=V.copy();obs5=V.copy();last=np.zeros(len(terms),'i4')
    panelV=np.zeros((8,len(terms)),'i4');past=[[] for _ in range(8)]
    panelraw=np.zeros((8,len(terms)),'i4')
    for j in range(512):
        p=ROOT/'train'/f'{j:03d}';u=ar(p,'uid');siz=ar(p,'size');dt=ar(p,'timestamp');x=ar(p,'x')
        term=lut[ar(p,'iid')];ok=np.repeat(~reject[u],siz)&(term>=0);at=term[ok]
        assert dt.max()<1790024448
        V+=np.bincount(at,minlength=len(terms))
        tm=np.repeat(dt,siz)[ok];np.maximum.at(last,at,tm)
        for field,total,nobs in [(3,sum4,obs4),(4,sum5,obs5)]:
            v=x[ok,field];keep=np.isfinite(v)
            total+=np.bincount(at[keep],weights=v[keep],minlength=len(terms))
            nobs+=np.bincount(at[keep],minlength=len(terms))
        if j in shards:
            panel=shards[j];retain=(~reject[u])&(assign[u]==panel)
            filtered=np.repeat(retain,siz)&(term>=0)
            panelV[panel]+=np.bincount(term[filtered],minlength=len(terms)).astype('i4')
            panelraw[panel]+=np.bincount(at,minlength=len(terms)).astype('i4')
            with np.load(BUDGET/'strict-parts'/f'{j:03d}.npz') as sz:hu=sz['hist']
            buyer=(hu&np.uint64(0xffffffff)).astype('i4')
            assert not np.any(reject[buyer])
            jj=idx[(hu>>np.uint64(32)).astype('i4')]
            mask=(jj>=0)&(assign[buyer]==panel)
            past[panel].append((jj[mask].astype('u8')<<np.uint64(32))|buyer[mask].astype('u8'))
        if j%128==127:print('profile',j+1,flush=True)
    with np.load(BUDGET/'real512-counts.npz') as z:np.testing.assert_array_equal(z['views'][ai],V)
    Hs=np.zeros_like(panelV)
    for g in range(8):
        with np.load(BUDGET/('real8-counts.npz' if g==0 else f'panel8_{g}-counts.npz')) as z:
            np.testing.assert_array_equal(panelraw[g],z['views'][ai])
        uniques=np.unique(np.concatenate(past[g]))
        Hs[g]=np.bincount((uniques>>np.uint64(32)).astype('i4'),minlength=len(terms))
    f4=np.divide(sum4,obs4,out=np.full(len(terms),np.nan),where=obs4>0)
    f5=np.divide(sum5,obs5,out=np.full(len(terms),np.nan),where=obs5>0)
    np.savez(WORK/'profile.npz',terms=terms,category=category,source_rows=V,f4=f4,f5=f5,last=last,all_index=ai,panel_views=panelV,panel_history=Hs)
    note=dict(evaluated_distinct_ids=len(terms),category_conflicts=len(diff),source_views_replayed=int(V.sum()),
      prior_mean_f4_available=int(np.isfinite(f4).sum()),prior_mean_f5_available=int(np.isfinite(f5).sum()),
      unique_panel_buyers=int((assign>=0).sum()),panel_buyer_memberships_before=npre,known_uid_overlap_after=0,
      panel_sizes=np.bincount(assign[assign>=0],minlength=8).tolist(),panel_history_counts=Hs.sum(1,dtype='i8').tolist(),
      panel_display_occurrences=panelV.sum(1,dtype='i8').tolist(),panels=PANELS,
      max_source_timestamp=int(last.max()),all_checked_512_view_counts_exact=True)
    save('inventory',note);print(note)
if __name__=='__main__':main()
