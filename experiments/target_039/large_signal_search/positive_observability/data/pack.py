"""Save occurrence-aligned status and proof metadata for every native source shard."""
import ctypes
import subprocess
import os
import json
import numpy as np
from .stage import HERE,WORK,CONTEXT,STATUS,MENU,CUT,load_shard,write

DIAGNOSTIC=['uid','feed','size','pos','category','previous_event_type','previous_event_source','vector_present',
            'original_positives','status','split','gap','added','candidate_slot']


def main(soft=False):
    output=WORK/'anchor16' if soft else WORK
    output.mkdir(exist_ok=True)
    transition=np.zeros((6,6),'i8')
    archive=np.load(WORK/'roster.npz')
    f,u,t,succ,menu,split,start,look=(archive[k] for k in ('f','uid','time','succ','menu','split','starts','look'))
    part=np.repeat(np.arange(512,dtype='i4'),np.diff(start));assert len(part)==len(f)
    hist=np.load(WORK/'history-tokens.npy',mmap_mode='r');length=np.load(WORK/'history-length.npy')
    so=WORK/'label.so'
    subprocess.run(['g++','-O3','-fPIC','-shared','-std=c++17',str(HERE/'label.cpp'),'-o',str(so)],check=True)
    fn=ctypes.CDLL(str(so)).label;fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*15;fn.restype=None
    totals=np.zeros(6,'i8');menus=np.zeros(11,'i8');mixed=np.zeros((3,4,3),'i8')
    sizes=[];diag=open(output/'diagnostic.part','wb')
    for p in range(512):
        ix=np.arange(start[p],start[p+1])
        dest=output/f'{p:03d}';dest.mkdir(exist_ok=True)
        offset,iid,idx,cat,pos,target=load_shard(p,('offset','iid','idx','cat','pos','target'))
        sz=np.diff(offset);n=len(ix);nc=len(iid);sizes.append(nc)
        ctx=np.full((n,8),-1,'i4');ctx[:,6]=menu[ix];ctx[:,7]=split[ix]
        has=succ[ix]>=0;q=succ[ix[has]]
        ctx[has,0]=part[q];ctx[has,1]=q-start[part[q]];ctx[has,2]=t[q];ctx[has,3]=t[q]-t[ix[has]]
        old=look[ix].astype('i4');new=np.full(n,-1,'i4');new[has]=look[q]
        status=np.zeros(nc,'u1');reason=np.zeros(nc,'u1');type_=np.full(nc,-1,'i1');source=np.full(nc,-1,'i1')
        eventslot=np.full(nc,-1,'i2');oldcode=np.full(nc,-1,'i2')
        args=(offset,iid,cat,target,old,new,length,hist,ctx,status,reason,type_,source,eventslot,oldcode)
        fn(n,int(soft),*[v.ctypes.data for v in args])
        if soft:
            original=np.load(WORK/f'{p:03d}'/'status.npy')
            transition+=np.bincount(original.astype('i4')*6+status,minlength=36).reshape(6,6)
            np.testing.assert_array_equal(original[original!=4],status[original!=4])
        assert np.array_equal(status>0,target.astype(bool)) and np.array_equal(status==1,eventslot>=0)
        own=(status==1)|(status==2);rr=np.flatnonzero(own);doc=np.searchsorted(offset[1:],rr,side='right')
        k=oldcode[rr].astype('i4');known=k>=0;ktyp=np.where(known,k//256,-1);ksrc=np.where(known,k%256,-1)
        positive=np.add.reduceat(target.astype('i4'),offset[:-1])
        pack=np.column_stack([u[ix[doc]],f[ix[doc]],sz[doc],pos[rr],cat[rr],ktyp,ksrc,idx[rr]>=0,
             positive[doc],status[rr],ctx[doc,7],ctx[doc,3],ctx[doc,4],rr-offset[doc]]).astype('i4')
        pack.tofile(diag)
        totals+=np.bincount(status,minlength=6);menus+=np.bincount(ctx[:,6],minlength=11)
        a=np.add.reduceat((status==1).astype('i4'),offset[:-1]);b=np.add.reduceat((status==2).astype('i4'),offset[:-1])
        both=(a>0)&(b>0)
        for s in (0,1,2):
            for g,maxgap in enumerate((3600,86400,7*86400,2**31-1)):
                v=both&(ctx[:,7]==s)&(ctx[:,3]<=maxgap)
                mixed[s,g]+=[v.sum(),a[v].sum(),b[v].sum()]
        for name,v in [('status',status),('reason',reason),('type',type_),('source',source),('slot',eventslot),('context',ctx)]:
            tmp=dest/(name+'-tmp.npy');np.save(tmp,v);os.replace(tmp,dest/(name+'.npy'))
        if p in (31,127,255):print('pack',p+1,totals,mixed[1,1].tolist(),mixed[2,1].tolist(),flush=True)
    diag.close();os.replace(output/'diagnostic.part',output/'diagnostic.bin')
    assert totals.sum()==sum(sizes)==246745836 and menus.sum()==3151208
    result=dict(source_rows=int(sum(sizes)),source_feeds=len(f),shards=512,cut=CUT,
        native='row order and offsets in /tmp/avito-sequential-transducer/train/NNN',
        alignment_rule='unique eight with at least 16 shared, differing older tail permitted, item in untracked tail is ambiguous' if soft else 'unique eight and whole visible suffix equals prior, with at least 16 events',
        status_codes=STATUS,menu_codes={**MENU,1:'anchor16 qualified'} if soft else MENU,context_columns=CONTEXT,diagnostic_columns=DIAGNOSTIC,
        notes={'flags':{'1':'unusable raw item ID','2':'duplicate in prior menu','4':'already in prior complete history','8':'repeated in new segment','16':'category changed at single new ID','32':'item present in nonmatching later tail (anchor16 sensitivity)'},
               'split':{'0':'outside disjoint temporal comparison','1':'both old and next strictly before cut','2':'both at/after cut, buyer has no occurrence before cut'},
               'original_target':'status > 0 exactly equals raw target, including ambiguous and excluded'},
        rows_by_status=totals.tolist(),feeds_by_menu_code=menus.tolist(),mixed_by_split_and_cumulative_gap=mixed.tolist(),
        mixed_gap_limits=[3600,86400,604800,'all'],mixed_columns=['feeds','observed_positive_occurrences','absent_positive_occurrences'])
    if soft:result['strict_rows_by_soft_status']=transition.tolist()
    write(HERE/('anchor16-inventory.json' if soft else 'inventory.json'),result);write(output/'manifest.json',result);print('FINAL',totals,mixed.tolist(),flush=True)

if __name__=='__main__':
    import sys
    main('--anchor16' in sys.argv[1:])
