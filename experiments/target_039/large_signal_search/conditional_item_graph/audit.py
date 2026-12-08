"""Replay sparse conditional ridge and matching-history prediction independently in NumPy."""
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-conditional-item-graph')
PRIOR=Path('/tmp/avito-implicit-action-als')
SEQ=Path('/tmp/avito-supervised-item-identity/trajectory-choice')
SEED=812083


def main():
    rng=np.random.default_rng(SEED)
    with np.load(PRIOR/'graph.npz') as old,np.load(WORK/'ridge.npz') as model:
        ids,pos,head,ho,hu,uo,ua=(old[k] for k in ['ids','offsets','head','ioff','iuser','uoff','uit'])
        target,prior,neigh,joint,diag,deg=(model[k] for k in ['target','head','nb','joint','naive','degree'])
    doc=np.load(PRIOR/'docs.npy',mmap_mode='r')
    assert np.array_equal(prior,ids[head]);d=np.diff(ho);N=len(uo)-1
    k=np.searchsorted(ids,target);ok=(k<len(ids))&(ids[k.clip(max=len(ids)-1)]==target)
    pick=np.unique(np.concatenate([rng.choice(ix,min(12,len(ix)),replace=False) for ix in [
        np.flatnonzero(ok&(deg==3)),np.flatnonzero(ok&(deg>=4)&(deg<20)),np.flatnonzero(ok&(deg>=20)&(deg<150)),
        np.flatnonzero(ok&(deg>=150)),np.flatnonzero(ok&np.isin(target,prior)),np.flatnonzero(ok&(neigh[:,0]<0))]]))
    assert len(pick)>=50
    def users(a):return hu[ho[a]:ho[a+1]]
    E=[];F=[];resids=[];ne=0;covcells=0;treat=[]
    for j in pick:
        u=doc[pos[k[j]]:pos[k[j]+1]]
        assert len(u)==deg[j] and np.all(u[1:]>u[:-1])
        # Enumerate every possible positive intersection from buyer postings, then count again from item postings.
        candidates=np.unique(np.concatenate([ua[uo[t]:uo[t+1]] for t in u]))
        candidates=candidates[prior[candidates]!=target[j]]
        co=np.array([len(np.intersect1d(u,users(a),assume_unique=True)) for a in candidates])
        cov=co-deg[j]*d[candidates].astype('f8')/N;valid=cov>0;ne+=len(candidates)
        ix=np.lexsort((candidates[valid],-cov[valid]/np.sqrt(d[candidates[valid]]+20.)))[:24]
        nb=candidates[valid][ix];right=cov[valid][ix];np.testing.assert_array_equal(nb,neigh[j][neigh[j]>=0])
        treat.append(len(nb))
        if not len(nb):continue
        vals=np.array([[len(np.intersect1d(users(a),users(b),assume_unique=True)) for b in nb] for a in nb])
        G=vals-d[nb].astype('f8')[:,None]*d[nb][None,:]/N+20*np.eye(len(nb))
        nd=right/np.diag(G);nj=np.linalg.solve(G,right)
        E.extend(abs(nd-diag[j,:len(nb)]));F.extend(abs(nj-joint[j,:len(nb)]));covcells+=G.size
        resids.append(abs(G@joint[j,:len(nb)].astype(float)-right).max())
    assert max(E)<1e-6 and max(F)<1e-6
    pred={}
    for tag in ('val','late-same','late-diff','late-same-near','late-diff-near'):
        arr=lambda key:np.load(SEQ/tag/(key+'.npy'),mmap_mode='r')
        obs=np.load(WORK/(tag+'.npy'),mmap_mode='r');foreign=np.load(WORK/(tag+'-foreign.npy'));uid=arr('uid')
        actual=foreign>=0; clock=arr('time'); assert np.all(foreign!=np.arange(len(foreign)))
        assert not (actual&(uid>0)&(uid==uid[foreign])).any() and np.all(clock[foreign[actual]]<=clock[actual])
        assert np.all(obs[~actual[arr('ctx')],3:]==0)
        real_hits=obs[:,2]>0;sham_hits=obs[:,5]>0
        rows=np.unique(np.concatenate([rng.choice(s,min(20,len(s)),replace=False) for s in [np.arange(len(obs)),np.flatnonzero(real_hits),np.flatnonzero(sham_hits),np.flatnonzero(obs[:,2]>=2)]]))
        ids_=arr('item');ctx=arr('ctx');hlen=arr('hlen');hist=arr('history_id')
        value=np.zeros((len(rows),6),'f4')
        for j,r in enumerate(rows):
            item=ids_[r];t=np.searchsorted(target,item)
            if t==len(target) or target[t]!=item:continue
            ns=neigh[t];ns=ns[ns>=0]
            for side,who in enumerate([ctx[r],foreign[ctx[r]]]):
                unique=set(hist[who,:hlen[who]].tolist()) if who>=0 else set()
                use=[a for a,raw in enumerate(prior[ns]) if raw in unique]
                for a in use:
                    value[j,3*side]+=diag[t,a];value[j,3*side+1]+=joint[t,a]
                value[j,3*side+2]=len(use)
        np.testing.assert_array_equal(value,obs[rows])
        pred[tag]=dict(rows=len(rows),nonzero_personal=int(real_hits[rows].sum()),nonzero_substituted=int(sham_hits[rows].sum()),maximum_absolute_error=0.,
                       foreign_history_from_later_feed=int((clock[foreign[actual]]>clock[actual]).sum()),empty_control_no_prior_donor=int((~actual).sum()),equal_rounded_time_count=int((clock[foreign[actual]]==clock[actual]).sum()))
    j=dict(seed=SEED,checked_targets=len(pick),checked_self_anchor_ids=int(np.isin(target[pick],prior).sum()),all_candidate_anchor_intersections=ne,
           centered_gram_cells=covcells,retained_neighbors=[min(treat),max(treat)],max_diagonal_error=float(max(E)),max_joint_solve_error=float(max(F)),
           max_Linf_residual_for_stored_float32_coefficients=float(max(resids)),observations=pred,
           history_control='No substituted donor has a later rounded timestamp. Equal-timestamp blocks can include unresolved within-block order. Missing previous or simultaneous foreign recipients produce three zero scores.')
    t=HERE/'audit.partial.json';t.write_text(json.dumps(j,indent=2)+'\n');t.replace(HERE/'audit.json');print(j,flush=True)


if __name__=='__main__':main()
