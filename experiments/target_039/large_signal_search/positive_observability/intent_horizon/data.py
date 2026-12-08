"""Use earlier history only for signed features; use the later snapshot only for source labels."""
from pathlib import Path
import json
import sys

import numpy as np
import polars as pl

from ..recovered_zeros.census import COLUMNS
from ..data.stage import CUT, WORK as OBS
from ...input_information.sequence_negatives.assess import hash64, pre_cut_buyers
from ...input_information.sequence_negatives.choice_pilot.data import ARCHIVE, normalize
from ...sequential_transducer.data import Shard, parts, vectors

HERE = Path(__file__).parent
WORK = Path('/tmp/avito-intent-horizon')
NF = 13


def save(name, value):
    (HERE / (name + '.json')).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def features(sh, g, slots, a, b, bank):
    """All paired features flip sign on participant exchange."""
    rows = sh.offset[g] + slots
    ci = sh.idx[rows]
    item = normalize(bank[ci.clip(0)])
    item[ci < 0] = 0
    dv = item[a] - item[b]
    scale = np.linalg.norm(dv, axis=1)
    valid = (np.linalg.norm(item[a], axis=1) > 0) & (np.linalg.norm(item[b], axis=1) > 0) & (scale > .005)
    den = np.maximum(scale, .005)
    h = sh.hidx[g, :sh.hlen[g]]
    hi = sh.hid[g, :len(h)]
    hc = sh.hcat[g, :len(h)]
    known = np.flatnonzero((h >= 0) & (hi > 0))
    _, first = np.unique(hi[known], return_index=True)
    ix = known[np.sort(first)]
    v = normalize(bank[h[ix]])
    nonzero = np.any(v, axis=1)
    ix, v = ix[nonzero][:32], v[nonzero][:32]
    n = len(ix)
    valid &= n >= 11
    same = sh.cat[rows[a], None] == hc[ix][None, :]
    sim = item @ v.T
    sa, sb = sim[a], sim[b]
    delta = (sa - sb) / den[:, None]
    raw = np.c_[sh.x[rows], sh.rank2[rows].astype('f4') / (2 * sh.size[g]), item @ normalize(sh.user[g])]
    nuisance = raw[a] - raw[b]

    def group(ids):
        if not len(ids):
            return np.zeros((len(a), 5))
        dp = delta[:, ids]
        side = same[:, ids]
        k = len(ids)
        weights = np.arange(k, 0, -1, dtype='f4')
        return np.column_stack((dp.mean(1), np.max(sa[:,ids], axis=1)-np.max(sb[:,ids],axis=1),
                (dp*side).sum(1)/np.maximum(side.sum(1),1),
                (dp*weights).sum(1)/weights.sum(), (np.sign(dp)).mean(1)))

    def build(order):
        recent = group(order[:5])
        old = group(order[8:32])
        middle = group(order[5:8])
        r, o = recent[:,0], old[:,0]
        switch = valid & (r*o < 0) & (np.minimum(abs(r),abs(o)) >= .02)
        x = np.column_stack((recent, old, r-middle[:,0], (r-o)*switch,
                             (recent[:,1]-old[:,1])*switch))
        x[~valid] = 0
        return x.astype('f4'), switch

    chrono = np.arange(n)
    real, switch = build(chrono)
    permutation = np.random.default_rng(int(sh.feed[g]) ^ 247891).permutation(n)
    sham, _ = build(permutation)
    # Exchangeable aggregate; order-weighted component is replaced with the unweighted average.
    long = group(chrono)
    long[:,3] = long[:,0]
    constant = np.column_stack((long, long, np.zeros((len(a),3)))).astype('f4')
    constant[~valid] = 0
    assert np.isfinite(real).all() and np.isfinite(nuisance).all()
    return nuisance.astype('f4'), real, sham, constant, switch, valid


def source():
    rows = np.load(OBS/'recovered-zeros'/'occurrences.npy',mmap_mode='r')
    df = pl.DataFrame({k:rows[:,j] for j,k in enumerate(COLUMNS)}).with_row_index('rr')
    # Largest new-history slot is chronologically oldest. Only row A can be the first witnessed candidate.
    exact_first = pl.col('event_slot') == pl.col('event_slot').max().over('feed')
    plus = df.filter(exact_first & (pl.col('target')==1)).select('feed','rr')
    both = plus.join(df.filter(pl.col('target')==0).select('feed','rr'),on='feed',suffix='_b')
    ia, ib = both['rr'].to_numpy(), both['rr_b'].to_numpy()
    x, y = rows[ia], rows[ib]
    delta_slots = x[:,12]-y[:,12]
    keep = (x[:,6]==y[:,6]) & (delta_slots>=4) & (x[:,16]>0)
    s,t = x[keep],y[keep]
    assert np.array_equal(s[:,[0,1,3,4,10,11,15,16]],t[:,[0,1,3,4,10,11,15,16]])
    order = np.lexsort((t[:,5], s[:,1], s[:,0]))
    s,t = s[order],t[order]
    n = len(s)
    result = dict(part=s[:,0],local=s[:,1],uid=s[:,3],feed=s[:,4],pos=np.c_[s[:,8],t[:,8]],
                  item=np.c_[s[:,5],t[:,5]],date=s[:,10],gap=s[:,11],steps=s[:,12]-t[:,12],
                  event=np.all(s[:,13:15]==t[:,13:15],axis=1),strict=s[:,15]>0,split=s[:,16])
    for k, c in [('nuis',11),('real',NF),('sham',NF),('long',NF)]:
        result[k]=np.empty((n,c),'f4')
    result['switch']=np.empty(n,bool); result['valid']=np.empty(n,bool)
    bank=vectors('train'); sh_id = -1
    ends=np.r_[0, 1+np.flatnonzero(s[1:,4]!=s[:-1,4]),n]
    for l,r in zip(ends[:-1],ends[1:]):
        if s[l,0]!=sh_id:
            sh_id=int(s[l,0]); sh=Shard('train',sh_id)
        g=int(s[l,1])
        assert sh.feed[g]==s[l,4] and sh.uid[g]==s[l,3]
        slots, rev=np.unique(np.r_[s[l:r,2],t[l:r,2]],return_inverse=True)
        a,b=np.split(rev,2); rr=sh.offset[g]+slots
        assert np.array_equal(sh.iid[rr[a]],s[l:r,5]) and np.array_equal(sh.iid[rr[b]],t[l:r,5])
        assert np.all(sh.target[rr[a]]==1) and np.all(sh.target[rr[b]]==0)
        values=features(sh,g,slots,a,b,bank)
        for name,val in zip(('nuis','real','sham','long','switch','valid'),values):
            result[name][l:r]=val
    fit=s[:,16]==1;hold=s[:,16]==2
    assert np.all(s[fit,10]+s[fit,11]<CUT) and np.all(s[hold,10]>=CUT)
    assert not len(np.intersect1d(s[hold,3],pre_cut_buyers()))
    assert not len(np.intersect1d(s[:,3],np.concatenate([Shard(z,p).uid for z in ('val','test') for p in parts(z)])))
    np.savez(WORK/'source.npz',**result)
    print(n,int(fit.sum()),int(hold.sum()),flush=True)


def official():
    v=np.load(ARCHIVE);f,i,off,base=(v[k] for k in ('f','i','off','b'));keys=f[off[:-1]]
    out=[];bank=vectors('val')
    for p in parts('val'):
        sh=Shard('val',p)
        for g,key in enumerate(sh.feed):
            k=np.searchsorted(keys,key);assert keys[k]==key
            sl=slice(sh.offset[g],sh.offset[g+1]);slots=np.argsort(sh.iid[sl],kind='stable')
            rows=np.arange(off[k],off[k+1]);np.testing.assert_array_equal(sh.iid[sl][slots],i[rows])
            cat=sh.cat[sl][slots]
            index=np.lexsort((i[rows],-base[rows],cat))
            st=np.r_[0,1+np.flatnonzero(np.diff(cat[index])),len(rows)]
            A=[];B=[]
            for lo,hi in zip(st[:-1],st[1:]):
                half=(hi-lo)//2
                if half:
                    A.append(index[lo:lo+half]);B.append(index[lo+half:lo+2*half])
            if not A:continue
            a,b=np.concatenate(A),np.concatenate(B)
            _,r,s,y,sw,valid=features(sh,g,slots,a,b,bank)
            out.append((rows[a],rows[b],r,s,y,sw,valid,np.full(len(a),k)))
    z={k:np.concatenate(vv) for k,vv in zip(('a','b','real','sham','long','switch','valid','g'),zip(*out))}
    assert len(np.unique(np.r_[z['a'],z['b']]))==2*len(z['a'])
    np.savez(WORK/'val.npz',**z)
    print('official paired',len(z['a']),flush=True)

if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    {'source':source,'val':official}[sys.argv[1]]()
