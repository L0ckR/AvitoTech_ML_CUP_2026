"""Check originally zero-labeled rows for an exact item in the next observed increment."""
import ctypes
import json
from pathlib import Path
import subprocess

import numpy as np

from ..data.stage import WORK, load_shard

HERE = Path(__file__).resolve().parent
COLUMNS = ['part','menu','slot','user','feed','item','cat','target','position','last_positive_pos',
           'old_timestamp','gap','event_slot','event_type','event_source','strict','split']


def main():
    m = np.load(WORK/'roster.npz')
    offsets, look, succ = (m[k] for k in ('starts','look','succ'))
    hist = np.load(WORK/'history-tokens.npy', mmap_mode='r')
    lengths = np.load(WORK/'history-length.npy', mmap_mode='r')
    output = WORK/'recovered-zeros'
    output.mkdir(exist_ok=True)
    library = output/'census.so'
    subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(HERE/'census.cpp'),'-o',str(library)],check=True)
    run = ctypes.CDLL(str(library)).match_candidates
    run.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 9
    run.restype = None
    seen, crosscheck, groups = 0, 0, []
    for part in range(512):
        folder = f'{part:03d}'
        ctx = np.load(WORK/'anchor16'/folder/'context.npy',mmap_mode='r')
        strict = np.load(WORK/folder/'context.npy',mmap_mode='r')[:,6] == 1
        off, ids, cat, pos, target, uid, feed, t = load_shard(part,('offset','iid','cat','pos','target','uid','feed','timestamp'))
        ix = np.arange(offsets[part], offsets[part+1])
        prior, after = look[ix].astype('i4'),look[succ[ix]].astype('i4')
        valid = ctx[:,6] == 1
        assert np.all(prior[valid] >= 0) and np.all(after[valid] >= 0) and np.all(succ[ix][valid] >= 0)
        assert np.all(ctx[valid,3] > 0)
        slots = np.full(len(ids),-1,'i2')
        args = [off,ids,cat,ctx,prior,after,lengths,hist,slots]
        run(len(feed), *[v.ctypes.data for v in args])
        rows = np.flatnonzero(slots>=0)
        doc = np.searchsorted(off[1:],rows,side='right')
        token = hist[after[doc],slots[rows]]
        assert np.array_equal((token & 0xffffffff).astype('i4'),ids[rows])
        assert np.array_equal(((token>>32)&255).astype('i4'),cat[rows])
        labels = np.load(WORK/'anchor16'/folder/'status.npy',mmap_mode='r')
        reason = np.load(WORK/'anchor16'/folder/'reason.npy',mmap_mode='r')
        np.testing.assert_array_equal(rows[target[rows]>0],np.flatnonzero((labels==1)&(reason==0)))
        seen += len(rows)
        crosscheck += int(target[rows].sum())
        lastpos = np.maximum.reduceat(np.where(target>0,pos,-1),off[:-1])
        groups.append(np.column_stack((np.full(len(doc),part),doc,rows-off[doc],uid[doc],feed[doc],ids[rows],
            cat[rows],target[rows],pos[rows],lastpos[doc],t[doc],ctx[doc,3],slots[rows],(token>>40)&255,
            (token>>48)&255,strict[doc],ctx[doc,7])).astype('i4'))
    records = np.concatenate(groups)
    assert len(records) == seen
    np.save(output/'occurrences.npy',records)
    def counts(sub):
        neg = sub[sub[:,7]==0]
        return dict(witnessed=len(sub),source_positives=int(sub[:,7].sum()),source_zeros=len(neg),
            zero_feeds=len(np.unique(neg[:,4])),zero_buyers=len(np.unique(neg[:,3])),
            zero_before_last_pos=int((neg[:,8]<=neg[:,9]).sum()),
            zero_type_counts=np.bincount(neg[:,13],minlength=11).tolist(),
            zero_source_counts=np.bincount(neg[:,14],minlength=31).tolist())
    result = {'columns':COLUMNS,'crosschecked_positive_count':crosscheck}
    for name, mask in [('strict',records[:,15]==1),('anchor16',np.ones(len(records),bool))]:
        result[name] = {tag:counts(records[mask & filt]) for tag,filt in [
            ('all',np.ones(len(records),bool)),('within_hour',records[:,11]<=3600),('within_day',records[:,11]<=86400),
            ('early_source',records[:,16]==1),('unseen_late_source',records[:,16]==2)]}
    (HERE/'counts.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k]['all']['source_zeros'] for k in ('strict','anchor16')}))

if __name__=='__main__':
    main()
