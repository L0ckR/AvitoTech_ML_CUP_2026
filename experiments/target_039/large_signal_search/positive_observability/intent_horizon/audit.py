"""Replay source input oddness and report the direct recent-vs-old conditional contrasts."""
import numpy as np
from .data import ARCHIVE, OBS, WORK, Shard, features, save, vectors
from .probe import choose, outcomes


def main():
    d=dict(np.load(WORK/'source.npz'));occ=np.load(OBS/'recovered-zeros'/'occurrences.npy',mmap_mode='r')
    rng=np.random.default_rng(942011);selected=rng.choice(len(d['uid']),48,replace=False);bank=vectors('train')
    err={k:0. for k in ('nuis','real','sham','long')};checks=0
    for p in np.unique(d['part'][selected]):
        sh=Shard('train',int(p))
        for j in selected[d['part'][selected]==p]:
            g=int(d['local'][j]);rr=np.arange(sh.offset[g],sh.offset[g+1])
            slots=np.array([np.flatnonzero(sh.iid[rr]==v).item() for v in d['item'][j]])
            assert np.array_equal(sh.target[rr[slots]],[1,0]) and np.array_equal(sh.pos[rr[slots]],d['pos'][j])
            o=occ[occ[:,4]==d['feed'][j]];a,b=[o[o[:,5]==v].squeeze(axis=0) for v in d['item'][j]]
            assert a[12]==o[:,12].max() and a[12]-b[12]>=4 and a[6]==b[6]
            rev=features(sh,g,slots,np.array([1]),np.array([0]),bank)
            for k,val in zip(err,rev[:4]):
                err[k]=max(err[k],float(abs(d[k][j]+val[0]).max()))
            assert rev[4][0]==d['switch'][j] and rev[5][0]==d['valid'][j]
            checks+=1
    assert max(err.values())<1e-5
    model=np.load(WORK/'model.npz');z=np.load(WORK/'val.npz');v=np.load(ARCHIVE)
    out={}
    for p in ('early','late'):
        globalmask=v[p][z['g']]&z['switch']
        a,b=z['a'],z['b'];y=v['y'];out[p]={}
        masks={'all':globalmask&(y[a]!=y[b]),'public_correct':globalmask&(y[a]>y[b]),'public_wrong':globalmask&(y[a]<y[b])}
        for tag,mask in masks.items():
            sign=(y[a[mask]].astype(int)-y[b[mask]].astype(int));sub={}
            for name,s in [('recent',z['real'][mask,0]),('older',z['real'][mask,5])]+[
                (k,np.clip(z[k][mask]/model[k+'_scale'],-5,5)@model[k+'_coef']) for k in ('real','sham','long')]:
                sub[name]=outcomes(s*sign)
            out[p][tag]=sub
    # Sensitivity for cases where the two original raw percentile vectors are similar as well as display positions.
    near=np.abs(d['pos'][:,0]-d['pos'][:,1])<=10
    within=np.sqrt(np.mean(d['nuis'][:,5:10]**2,axis=1))<=.2
    counts={}
    for k, m in [('near_codes_matched_ranks',near&d['event']&within&d['valid']),
                 ('primary_matched_ranks',near&d['event']&within&d['switch'])]:
        counts[k]={side:len(choose(d,m&(d['split']==code))) for side,code in [('fit',1),('hold',2)]}
        pick=choose(d,m&(d['split']==2))
        counts[k]['recent']=outcomes(d['real'][pick,0])
    save('audit',dict(raw_pairs_replayed=checks,maximum_antisymmetry_error=err,
                      label_discordant_official_pairs=out,matched_original_percentiles=counts))

if __name__=='__main__':main()
