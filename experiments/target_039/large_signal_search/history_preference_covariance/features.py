"""Per-buyer, per-category Gaussian geometry from earlier views of distinct listings."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..sequential_transducer.data import Shard, parts, vectors
from ..retrieved_history_ranker import evaluate as ev, seed_pool


HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-history-preference-covariance')
D = 16
PERIODS = (12, 64)
FIELDS = ('location', 'reliability', 'shape', 'normalizer', 'rotated_shape')
COLS = [f'{f}_{p}' for p in PERIODS for f in FIELDS]


def directions(raw):
    x = raw.astype('f4')
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)


def population():
    WORK.mkdir(exist_ok=True)
    out = WORK / 'basis.npz'
    if out.exists():
        card = json.loads((HERE/'basis.json').read_text())
        if ev.sha(out) != card['basis_sha']:
            raise ValueError('Changed covariance basis')
        with np.load(out) as z:
            return z['center'], z['axes']
    rng = np.random.default_rng(53197)
    excluded = np.unique(np.concatenate([Shard(split,k).uid for split in ('val','test') for k in parts(split)]))
    excluded = excluded[excluded > 0]
    chosen = rng.choice(parts('train'), 32, replace=False)
    matrices = []
    categories = []
    bank = vectors('train')
    for part in chosen:
        s = Shard('train', part)
        allowed = np.repeat(~np.isin(s.uid,excluded), s.size) & (s.idx >= 0)
        rows = np.flatnonzero(allowed)
        selected = rng.choice(rows, min(8192,len(rows)), replace=False)
        x = directions(bank[s.idx[selected]])
        good = np.any(x, axis=1)
        matrices.append(x[good]); categories.append(s.cat[selected][good])
    data = np.concatenate(matrices)
    cat = np.concatenate(categories)
    center = np.zeros((64,128),'f4')
    axes = np.zeros((64,128,D),'f4')
    counts = np.bincount(cat, minlength=64)
    for category in range(64):
        if category and counts[category] < 256:
            center[category], axes[category] = center[0], axes[0]
            continue
        x = data[cat==category] if category else data
        m = x.mean(0,dtype='f8')
        z = x - m
        eig, vec = np.linalg.eigh(z.T @ z / len(z))
        top = vec[:,-D:][:,::-1]
        sign = np.sign(top[np.argmax(np.abs(top),axis=0),np.arange(D)])
        center[category] = m
        axes[category] = (top*sign) / np.sqrt(np.maximum(eig[-D:][::-1],1e-5))
    np.savez(out,center=center,axes=axes)
    ev.write_report(HERE/'basis.json',dict(parts=chosen.tolist(), samples=len(data), category_counts=counts.tolist(),
                    excluded_known_buyers=len(excluded), basis_sha=ev.sha(out), dimensions=D, protocol_sha=ev.sha(HERE/'protocol.md')))
    return center, axes


def coordinates(index, category, bank, center, axes):
    z = np.zeros((len(index),D),'f4')
    mask = index >= 0
    valid = np.zeros(len(index),bool)
    if mask.any():
        x = directions(bank[index[mask]])
        valid[mask] = np.any(x,axis=1)
        categories = category[mask]
        for c in np.unique(categories):
            take = categories == c
            z[np.flatnonzero(mask)[take]] = (x[take]-center[c]) @ axes[c]
    return z, valid


def profile(candidates, history, ages):
    values = np.zeros((len(candidates),len(COLS)),'f4')
    eye = np.eye(D)
    for j, period in enumerate(PERIODS):
        weights = np.exp2(-ages / period)
        weights /= weights.sum()
        effective = 1 / (weights @ weights)
        base = history.T @ weights
        mean = base * effective / (effective+4)
        offset = j*len(FIELDS)
        values[:,offset] = candidates @ mean - .5 * (mean @ mean)
        values[:,offset+1] = np.log1p(effective)
        if len(history) < 2:
            continue
        spread = history-base
        cov = (spread.T * weights) @ spread / max(1-weights@weights,1e-8)
        cov = (8*eye+(effective-1)*cov) / (8+effective-1)
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            raise ValueError('Nonpositive regularized covariance')
        info = eye - np.linalg.solve(cov,eye)
        residual = candidates-mean
        for index, matrix in ((2,info),(4,np.roll(info,(7,7),axis=(0,1)))):
            values[:,offset+index] = .5*np.sum((residual@matrix)*residual,axis=1)
        values[:,offset+3] = -.5*logdet
    return values


def transform(split):
    center,axes = population()
    path=WORK/f'{split}.parquet'
    receipt=HERE/f'{split}-inputs.json'
    keys,off=seed_pool.canonical(split)
    if receipt.exists():
        card=json.loads(receipt.read_text())
        if ev.sha(path)!=card['output_sha'] or card['code_sha']!=ev.sha(Path(__file__)) or card['basis_sha']!=ev.sha(WORK/'basis.npz'):
            raise ValueError('Changed covariance inputs')
        frame=pl.read_parquet(path)
    else:
        bank=vectors(split)
        frames=[]
        for k in parts(split):
            s=Shard(split,k)
            items,ok=coordinates(s.idx,s.cat,bank,center,axes)
            idx=s.hidx.ravel(); cat=s.hcat.ravel()
            hist,hvalid=coordinates(idx,cat,bank,center,axes)
            hist=hist.reshape((*s.hidx.shape,D));hvalid=hvalid.reshape(s.hidx.shape)
            result=np.zeros((len(s.iid),len(COLS)),'f4')
            for i in range(len(s)):
                start,end=s.offset[i:i+2]
                hc=s.hcat[i];hid=s.hid[i]
                ht=np.flatnonzero(hvalid[i] & (hid>0) & (np.arange(len(hc))<s.hlen[i]))
                if not len(ht):
                    continue
                _,first=np.unique(hid[ht],return_index=True)
                ht=ht[np.sort(first)]
                itemcats=s.cat[start:end]
                for c in np.intersect1d(hc[ht],itemcats[ok[start:end]]):
                    h=ht[hc[ht]==c]
                    take=start+np.flatnonzero((itemcats==c)&ok[start:end])
                    result[take]=profile(items[take],hist[i,h],h.astype('f8'))
            frames.append(pl.DataFrame({'feed_id':np.repeat(s.feed,s.size),'item_id':s.iid,
                          **{n:result[:,j] for j,n in enumerate(COLS)}}))
            if (k+1)%16==0:
                print(split,'features',k+1,flush=True)
        frame=pl.concat(frames).sort(ev.KEY)
        if not frame.select(ev.KEY).cast(keys.schema).equals(keys) or not np.isfinite(frame.select(COLS).to_numpy()).all():
            raise ValueError('Incomplete or nonfinite covariance features')
        temp=path.with_suffix('.part');frame.write_parquet(temp);temp.replace(path)
        ev.write_report(receipt,dict(rows=len(keys),feeds=len(off)-1,columns=COLS,output_sha=ev.sha(path),
                             basis_sha=ev.sha(WORK/'basis.npz'),code_sha=ev.sha(Path(__file__)),
                             informative_candidates=int((frame['normalizer_64']!=0).sum())))
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError('Unexpected scoring coordinates')
    return frame.select(COLS).to_numpy()


if __name__=='__main__':
    import sys
    transform(sys.argv[1])
