"""Verify the historical train exporter reproduces the frozen official native arrays without consuming labels."""
import numpy as np

from . import export as ex
from .probe_data import original,sha


def inspect(requests):
    state=ex.create();api,kernel=ex.bind()
    terms=np.unique(np.concatenate([ex.arr(role,p,'iid') for role,p in requests]))
    ts=np.concatenate([ex.arr(role,p,'timestamp') for role,p in requests]);limits=ex.day(ts)
    meta=np.memmap(ex.META,dtype='i4',mode='r').reshape(-1,8)
    banks=[np.memmap(f,dtype=t,mode='r') for f,t in ((ex.latest.ITEMS,'i4'),(ex.TYPES,'u1'),(ex.OLD_ITEMS,'i4'),(ex.OLD_TYPES,'u1'))]
    assert meta[:,1].max()<int(limits.min())*86400-10800
    idx=api.prepare(terms,len(terms),meta,len(meta),*banks,int(limits.min()),int(limits.max()))
    result={}
    try:
        for role,p in requests:
            u,t,off,iid=(ex.arr(role,p,k) for k in ('uid','timestamp','offset','iid'))
            hf,h=ex.reader(ex.inventory(role),role,p)
            v=np.empty((len(iid),len(ex.FIELDS)),'f4');audit=np.zeros(4,'i8')
            assert api.query(idx,len(u),u,ex.day(t),t,off,iid,hf,h,v,audit)==0
            assert audit[1]==0 and audit[2]==0
            actual=original(role,p)
            np.testing.assert_array_equal(v,actual)
            result[f'{role}-{p:03d}']={'feeds':len(u),'rows':len(iid),'sha':sha(v),'own_removed':int(audit[0]),
                                         'capped':int(audit[3]),'absolute_max_error':float(np.abs(actual-v).max())}
    finally:api.close_index(idx)
    ex.atomic_json(ex.HERE/'official-parity.json',{'source_sha':state['sorted_shards_sha'],'kernel_sha':kernel,'shards':result})
    print(result,flush=True)


if __name__=='__main__':inspect([('val',0),('val',63),('test',0),('test',63)])
