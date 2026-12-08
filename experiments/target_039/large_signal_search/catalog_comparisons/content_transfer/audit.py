"""Use closed triangle and endpoint reversal checks to distinguish pointwise and pairwise scores."""
import json
import numpy as np
from ...sequential_transducer.data import ROOT,vectors
from ...audience_likelihood.stage import BANK,WORK as PROJ
from ..agent.stage import WORK as EXACT,ar
from .stage import HERE,WORK,library,make_features,CUT

def main():
    lib=library();records=ar(EXACT,'market');ff=ar(BANK,'source-feed')[records[:,7]]
    old=ar(BANK,'source-timestamp')[records[:,7]]<=CUT
    # Keep the regime indicator fixed on the entire triangle. Otherwise a change
    # in the near/far model intercept could create an apparent cycle by itself.
    w=np.load(WORK/'weights.npz');wg=w['generic'][:33]+.5*w['generic'][33:66];wr=w['real'][:14]+.5*w['real'][14:]
    vi=vectors('train');pcs=ar(PROJ,'train-item')
    samples=[];rev=[];native=[];generic=[];chained=[]
    for p in sorted((ROOT/'train').glob('[0-9][0-9][0-9]'))[:16]:
        q={k:ar(p,k) for k in ('iid','idx','cat','x','rank2','uid','user','hid','hidx','hcat','hlen')}
        q['off']=ar(p,'offset').astype('i4');f=ar(p,'feed')
        rows=np.flatnonzero(old&np.isin(ff,f))
        if not len(rows):continue
        rows=np.random.default_rng(173430+int(p.name)).choice(rows,min(128,len(rows)),replace=False)
        sort=np.argsort(f);fr=sort[np.searchsorted(f[sort],ff[rows])]
        ri=records[rows,:3];slots=[]
        for j,ids in zip(fr,ri):
            sl=q['iid'][q['off'][j]:q['off'][j+1]]
            slots.append([q['off'][j]+np.flatnonzero(sl==k).item() for k in ids])
        a,b,c=np.asarray(slots).T
        seq=[]
        for u,v in [(a,b),(b,c),(c,a),(b,a)]:
            seq.append(make_features(lib,np.column_stack((fr,u,v)).astype('i4'),q,vi,pcs))
        for k in range(3):rev.append(np.max(np.abs(seq[0][k]+seq[3][k])))
        ok=seq[0][3][:,0]>=2;samples.append(int(ok.sum()))
        cyc=sum(z[0].astype('f8') for z in seq[:3])@wg
        generic.extend(cyc[ok]);cy=sum(z[1].astype('f8') for z in seq[:3])@wr;native.extend(cy[ok])
        chained.extend(np.max(abs(sum(z[1].astype('f8') for z in seq[:3])),axis=1)[ok])
    assert max(rev)<1e-6 and max(abs(np.asarray(generic)))<1e-5
    if not np.any(np.abs(native)>1e-6):raise RuntimeError('No learned opponent-specific information')
    out=dict(eligible_checked_triangles=len(native),max_reversal_error=max(rev),generic_max_cycle_error=float(np.max(np.abs(generic))),
             real_score_nonzero_cycles=int((np.abs(native)>1e-6).sum()),real_score_cycle_abs_median=float(np.median(np.abs(native))),
             real_score_cycle_abs_p95=float(np.quantile(np.abs(native),.95)),raw_feature_nonzero_cycles=int((np.asarray(chained)>1.e-6).sum()),
             fixed_near_regime_all_three_edges=True)
    (HERE/'audit.json').write_text(json.dumps({k:float(v) if isinstance(v,np.floating) else v for k,v in out.items()},indent=2)+'\n');print(out)
if __name__=='__main__':main()
