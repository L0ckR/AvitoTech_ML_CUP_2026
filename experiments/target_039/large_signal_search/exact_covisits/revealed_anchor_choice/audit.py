"""Reconstruct selected matched anchor contrasts and validation rows without the native fitter."""
import numpy as np
from .fit import PAIRS,STAGE,WORK,ARMS,SLOTS,cal,read,report,load,vectors,digest


def run():
    with np.load(WORK/'bank-index.npz') as z:
        a=z['anchor'];count=z['count'];cell=z['cell'];perm=z['perm']
    np.testing.assert_array_equal(cell,cell[perm]);assert len(np.unique(perm))==len(perm)
    rng=np.random.default_rng(88631)
    pool=np.flatnonzero((count>=5)&(count<=48)&(perm!=np.arange(len(a))))
    aa=rng.choice(pool,24,replace=False)
    bb=perm[aa];idx=np.unique(np.r_[aa,bb]);chosen=a[idx]
    raw={int(v):[] for v in chosen}
    rows=np.load(WORK/'donor-rows.npy')
    residual=np.load(WORK/'donor-residual.npy')
    d={k:read(PAIRS,k) for k in ('ctx','uid','time','feed','pidx','nidx','pos','neg','ipos','ineg')}
    c=d['ctx'][rows];u=d['uid'][c];assert len(set(u))==len(rows) and not np.any(cal(u))
    assert d['time'][c].max()<1789689600
    banned=np.unique(np.concatenate([load(x)['uid'] for x in ('late-same','late-diff','late-same-near','late-diff-near','val','test')]))
    assert len(np.intersect1d(u,banned))==0
    bank=vectors('train');by_feed=np.full(int(d['feed'].max())+1,-1,'i4');by_feed[d['feed'][c]]=np.arange(len(rows),dtype='i4')
    checks=0
    for j in range(512):
        folder=STAGE/'train'/f'{j:03d}';f=read(folder,'feed')
        rr=by_feed[f.clip(max=len(by_feed)-1)];ok=(rr>=0)&(f<len(by_feed))
        loc=np.flatnonzero(ok);r=rr[loc]
        history=read(folder,'hid')[loc,:SLOTS]
        z=np.searchsorted(chosen,history).clip(max=len(chosen)-1)
        hits=np.unique(np.where(chosen[z]==history)[0])
        for g in hits:
            row=rows[r[g]];pp=bank[d['pidx'][row]].astype('f8');nn=bank[d['nidx'][row]].astype('f8')
            delta=pp/np.linalg.norm(pp)-nn/np.linalg.norm(nn)
            np.testing.assert_equal(int(read(folder,'uid')[loc[g]]),int(u[r[g]]))
            if checks<150:
                offset=read(folder,'offset');sl=slice(offset[loc[g]],offset[loc[g]+1])
                item=read(folder,'iid')[sl];pos=read(folder,'pos')[sl];target=read(folder,'target')[sl]
                cat=read(folder,'cat')[sl]
                hp=(item==d['pos'][row])&(pos==d['ipos'][row])&(target==1)
                hn=(item==d['neg'][row])&(pos==d['ineg'][row])&(target==0)
                assert hp.any() and hn.any() and cat[hp][0]==cat[hn][0] and abs(int(pos[hp][0])-int(pos[hn][0]))<=10
                checks+=1
            for iid in set(chosen[z[g]][chosen[z[g]]==history[g]]):
                raw[int(iid)].append(delta*residual[r[g]])
    real=read(WORK,'real')
    mass=np.bincount(cell,count)
    err=[]
    for x,y in zip(aa,bb):
        # The cell mean cancels exactly between two anchors after undoing leave-one-anchor-out shrinkage.
        def recover(k):
            N=mass[cell[k]]
            return real[k]*((count[k]+16)*(N-count[k])/(count[k]*N))
        np.testing.assert_equal(len(raw[int(a[x])]),count[x]);np.testing.assert_equal(len(raw[int(a[y])]),count[y])
        diff=np.mean(raw[int(a[x])],axis=0)-np.mean(raw[int(a[y])],axis=0)
        err.append(float(abs(diff-(recover(x)-recover(y))).max()))
    assert max(err)<2e-6
    z=load('val')
    with np.load(WORK/'val.npz') as mm:y=mm['values']
    valerr=0.;flip=read(WORK,'flip')
    for r in rng.choice(len(y),256,replace=False):
        owner=z['ctx'][r];ids=set(z['history_id'][owner,:min(int(z['hlen'][owner]),SLOTS)])
        ids.discard(0)
        ids={k for k in ids if k>0}
        v=z['cvec'][r].astype('f8');v/=max(float(np.linalg.norm(v)),1.)
        ix=np.searchsorted(a,sorted(ids)).clip(max=len(a)-1)
        ix=[g for g,h in zip(ix,sorted(ids),strict=True) if a[g]==h]
        pred=np.zeros(3)
        for g in ix:
            pred+=[v@real[g],v@real[perm[g]],v@flip[g]]
        pred/=max(len(ids),1)
        valerr=max(valerr,float(np.max(np.abs(pred-y[r]))))
    assert valerr<1e-6
    report('audit.json',dict(training_buyers=len(rows),disjoint_from_donor_calibration_users=True,
       disjoint_from_all_known_official_and_late_source_buyers=True,matched_anchor_contrasts=len(aa),
       source_raw_position_and_label_checks=checks,maximum_anchor_contrast_error=max(err),val_row_replays=256,
       maximum_val_score_error=valerr,permutation_preserves_all_cells=True,bank_index_sha256=digest(WORK/'bank-index.npz')))


if __name__=='__main__':run()
