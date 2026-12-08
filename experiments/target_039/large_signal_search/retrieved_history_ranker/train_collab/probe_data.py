"""Rebuild the eight native inputs after removing the entire set of known official buyers from donors."""
import hashlib
import json
import tempfile
import time

import numpy as np

from . import export as ex
from ..event_counts import build as types

OUTPUT = ex.WORK / 'probe'
RECEIPT = ex.HERE / 'probe-inputs.json'


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).view('u1')).hexdigest()


def excluded_buyers():
    ids = np.unique(np.concatenate([ex.arr(split, k, 'uid') for split in ('val', 'test')
                                   for k in sorted(ex.inventory(split))]))
    return ids[ids > 0]


def original(split, part):
    """Load all eight official-style features in raw candidate order, validating native train keys."""
    if split == 'train':
        return ex.read_part(part)
    if split not in ('val', 'test'):
        raise ValueError('Unknown split')
    name = f'{split}-{part:03d}.npy'
    seq = np.load(ex.latest.WORK / name, mmap_mode='r')
    counts = np.load(types.WORK / name, mmap_mode='r')
    if seq.shape != (len(ex.arr(split,part,'iid')), 4) or counts.shape != (len(seq), 10):
        raise ValueError('Source arrays differ from native candidates')
    return np.column_stack((seq[:, :3], counts.sum(axis=1), counts[:, :4])).astype('f4', copy=False)


def read(split, part, receipt):
    arr = np.load(OUTPUT / f'{split}-{part:03d}.npy', mmap_mode='r')
    row = receipt['shards'][f'{split}-{part:03d}']
    if sha(arr) != row['arrays_sha'] or native_keys(split,part) != row['keys_sha']:
        raise ValueError('Probe inputs or request ids changed')
    return arr


def native_keys(split, part):
    f, off, iid = [ex.arr(split,part,key) for key in ('feed', 'offset', 'iid')]
    return sha(np.column_stack((np.repeat(f,np.diff(off)),iid)))


def stage():
    start=time.monotonic()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    state=ex.create(); api, kernel_sha=ex.bind()
    exclude=excluded_buyers()
    roster=np.memmap(ex.META, dtype='i4', mode='r').reshape(-1,8)
    blocked=np.isin(roster[:,0],exclude)
    meta=np.ascontiguousarray(roster[~blocked]); owners=np.unique(meta[:,0]); removed=np.unique(roster[blocked,0])
    assert meta[:,0].min()>0 and not np.intersect1d(owners,exclude).size
    val_parts=sorted(ex.inventory('val'))
    inputs=[('train',p) for p in ex.PILOT]+[('val',p) for p in val_parts]
    caches={s:ex.inventory(s) for s in ('train','val')}
    terms=np.unique(np.concatenate([ex.arr(s,p,'iid') for s,p in inputs]))
    dates=np.concatenate([ex.day(ex.arr(s,p,'timestamp')) for s,p in inputs])
    banks=[np.memmap(x,dtype=t,mode='r') for x,t in ((ex.latest.ITEMS,'i4'),(ex.TYPES,'u1'),(ex.OLD_ITEMS,'i4'),(ex.OLD_TYPES,'u1'))]
    idx=api.prepare(terms,len(terms),meta,len(meta),*banks,int(dates.min()),int(dates.max()))
    print('scoring',len(terms),'item ids, excluded',len(removed),'known train donor IDs',flush=True)
    rows={}
    reference_sha={role:hashlib.sha256() for role in ('seq','types')}
    try:
        for s,p in inputs:
            uid,ts,off,iid,feed=[ex.arr(s,p,k) for k in ('uid','timestamp','offset','iid','feed')]
            hf,h=ex.reader(caches[s],s,p)
            raw=np.empty((len(iid),8),dtype='f4'); audit=np.zeros(4,dtype='i8')
            if api.query(idx,len(uid),uid,ex.day(ts),ts,off,iid,hf,h,raw,audit):
                raise ValueError('Query violated temporal contract')
            assert np.all(np.isfinite(raw)) and raw.min()>=0
            old=original(s,p); assert np.all(raw[:,3:]<=old[:,3:]) and np.all(raw[:,1]<=old[:,1]); same=raw[:,3]==old[:,3]
            np.testing.assert_allclose(raw[same],old[same],rtol=2e-7,atol=1e-12)
            key=f'{s}-{p:03d}';src=OUTPUT / f'{key}.npy'
            if s=='val':
                if audit[0] or audit[1]:raise ValueError('An official owner or earlier duplicate donor entered official validation')
                for role,where in [('seq',ex.latest.WORK),('types',types.WORK)]:
                    reference_sha[role].update(np.load(where/f'{key}.npy',mmap_mode='r').view('u1'))
            ex.disk_guard(raw.nbytes+128)
            with tempfile.NamedTemporaryFile(dir=OUTPUT,delete=False) as tmp:
                np.save(tmp,raw);dest=ex.Path(tmp.name)
            dest.replace(src)
            rows[key]={'feeds':len(feed),'rows':len(iid),'keys_sha':native_keys(s,p),'arrays_sha':sha(raw),
                       'original_sha':sha(old),'equal_full_count':int(same.sum()),'changed_seq':int((raw[:,0]!=old[:,0]).sum()),
                       'min_ts':int(ts.min()),'max_ts':int(ts.max()),'removed_own_after_global':int(audit[0])}
            if s=='train' or p%16==15:print(key,len(iid),round(time.monotonic()-start,1),flush=True)
    finally:api.close_index(idx)
    reference={k:v.hexdigest() for k,v in reference_sha.items()}
    seq_card=json.loads((ex.latest.HERE/'build.json').read_text());type_card=json.loads((types.HERE/'build.json').read_text())
    assert reference['seq']==seq_card['feature_sha256'] and reference['types']==type_card['feature_sha256']
    card={'shards':rows,'fields':list(ex.FIELDS),'blocked_official_ids':len(exclude),'blocked_real_train_donors':len(removed),
          'kept_train_donors':len(owners),'drop_snapshot_windows':int(blocked.sum()),'blocked_ids_sha':sha(exclude),
          'source_sha':state['sorted_shards_sha'],'kernel_sha':kernel_sha,'reference_official_sha':reference,
          'seconds':time.monotonic()-start}
    ex.atomic_json(RECEIPT,card)


if __name__=='__main__':stage()
