"""Export bracketed logged zeros, their actual later evidence, and an outside geometry control."""
import ctypes
import os
import subprocess
import numpy as np
from ...data.stage import WORK as ORIGIN,load_shard
from ....input_information.sequence_negatives.assess import hash64
from .pairs import HERE,WORK,NAMES,save,write,name

EXTRA=('rows','recovery','future_slot','outside_slot','outside_recovery','outside_future_slot','mirror_error')


def main():
    r=np.load(ORIGIN/'roster.npz');start=r['starts'];all_u=r['uid'];look=r['look'];succ=r['succ']
    length=np.load(ORIGIN/'history-length.npy');hist=np.load(ORIGIN/'history-tokens.npy',mmap_mode='r')
    so=WORK/'interval.so';subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared',str(HERE/'interval.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));zero=lib.zeros;scan=lib.intervals
    zero.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*12;zero.restype=None
    scan.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*12;scan.restype=ctypes.c_int
    passes={};blobs={k:[] for k in NAMES};counts={k:[] for k in NAMES}
    for arm in NAMES:
        pairs=dict(np.load(name(arm,'pairs')));select=np.flatnonzero((pairs['left_target']==1)&(pairs['right_target']==1)&(pairs['left_position']<pairs['right_position']))
        seq=np.lexsort((-pairs['left_event_slot'][select],pairs['feed'][select],pairs['part'][select]));sel=select[seq]
        p={k:v[sel] for k,v in pairs.items()};p['pair_index']=sel.astype('i4')
        same=np.r_[False,(p['feed'][1:]==p['feed'][:-1])&(p['left_slot'][1:]==p['right_slot'][:-1])]
        p['run_id']=np.cumsum(~same,dtype='i4')-1;p['raw_adjacent']=p['left_event_slot']-p['right_event_slot']==1
        orig=p['raw_adjacent'];adj_same=same&orig&np.r_[False,orig[:-1]]
        p['raw_run_id']=np.where(orig,np.cumsum(orig&~adj_same,dtype='i4')-1,-1)
        passes[arm]=p
    for sh in range(512):
        a=np.arange(start[sh],start[sh+1]);n=len(a);prev=look[a].astype('i4');nxt=look[succ[a]].astype('i4')
        ctx=np.load(ORIGIN/'anchor16'/f'{sh:03d}'/'context.npy',mmap_mode='r')
        off,it,pos,cat,target=load_shard(sh,('offset','iid','pos','cat','target'))
        needed=np.zeros(n,'u1');selections={}
        for k,p in passes.items():
            ab=np.searchsorted(p['part'],[sh,sh+1]);sel=slice(*ab);selections[k]=sel;needed[p['menu'][sel]]=1
        assert np.all(ctx[needed.astype(bool),6]==1)
        st=np.zeros(len(it),'u1');ever=np.full(len(it),-1,'i2')
        args=(off,it,cat,ctx,prev,nxt,length,hist,needed,st,ever)
        zero.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*len(args)
        zero(n,*[v.ctypes.data for v in args])
        for k,p in passes.items():
            sel=selections[k];d=p['menu'][sel];l=p['left_position'][sel];u=p['right_position'][sel]
            np.testing.assert_array_equal(ever[off[d]+p['left_slot'][sel]],p['left_actual_event_slot'][sel])
            np.testing.assert_array_equal(ever[off[d]+p['right_slot'][sel]],p['right_actual_event_slot'][sel])
            cap=np.sum(off[d+1]-off[d]);cnt=np.zeros(len(d),'i4');out=np.empty((cap,7),'i4')
            args=(off,it,pos,cat,target,st,ever,d,l,u,cnt,out)
            size=scan(len(d),*[v.ctypes.data for v in args]);assert size==cnt.sum()
            counts[k].append(cnt);blobs[k].append(out[:size].copy())
    results={}
    for k,p in passes.items():
        num=np.concatenate(counts[k]);offs=np.r_[0,num.cumsum()].astype('i4');extra=np.concatenate(blobs[k])
        p.update(dict(zip(EXTRA,extra.T)));p['offset']=offs
        p['recovered_zero']=p['recovery']==1;p['ambiguous_raw']=p['recovery']==2
        save(name(k,'passes'),**p)
        results[k]=stats(p)
        print(k,results[k]['all_all'],flush=True)
    write('brackets',results)
    write('manifest',dict(pair_directory=str(WORK),pair_columns=list(passes['real'].keys()),inside_fields=EXTRA,
          inside_slot='rows is relative to original menu, flat native row = Shard.offset[menu]+rows',outer_slot='outside_slot=-1 if no same-category exterior comparison within two mirrored original positions',
          future_slot='actual newest-first source history slot, for real and null alike',recovery='0 absent from complete observed increment, 1 uniquely observed, 2 unresolved/repeated/contradictory',
          shuffled='assigned order only; all original item/category/label/type/source and original position preserved',shard_root='/tmp/avito-sequential-transducer/train'))
    local_manifest = WORK / 'manifest.json.tmp'
    local_manifest.write_bytes((HERE / 'manifest.json').read_bytes())
    os.replace(local_manifest, WORK / 'manifest.json')


def stats(p):
    n=len(p['feed']);off=p['offset'];counts=np.diff(off);parent=np.repeat(np.arange(n,dtype='i4'),counts)
    z=p['recovery'];other=p['outside_recovery']
    # A single interior and an exterior original zero from each available bracket. Choose by geometry and a neutral hash.
    matched=np.flatnonzero((p['outside_slot']>=0)&(z!=2)&(other!=2))
    key=hash64(p['feed'][parent[matched]].astype('u8')*np.uint64(2**32)+p['rows'][matched].astype('u8')+np.uint64(150013))
    ordered=matched[np.lexsort((key,p['mirror_error'][matched],parent[matched]))]
    one=ordered[np.r_[True,np.diff(parent[ordered])!=0]]
    results={}
    for tag,scope in [('all',np.ones(n,bool)),('early',p['split']==1),('late',p['split']==2),('strict',p['strict']==1)]:
        for span,seconds in [('1h',3600),('24h',86400),('all',2**31-1)]:
            out={}
            for adj,lag in [('projected',np.ones(n,bool)),('raw_adjacent',p['raw_adjacent'])]:
                q=scope&(p['gap']<=seconds)&lag;s=q[parent];idx=one[q[parent[one]]];both=z[idx]==1;ext=other[idx]==1
                withzero=q&(counts>0);unique=np.unique((p['feed'][parent[s]].astype('i8')<<32)|p['rows'][s])
                out[adj]=dict(pairs=int(q.sum()),feeds=len(np.unique(p['feed'][q])),buyers=len(np.unique(p['uid'][q])),
                    bracket_with_at_least_one_logged_zero=int(withzero.sum()),buyers_with_zero=len(np.unique(p['uid'][withzero])),
                    inner_occurrences=int(s.sum()),unique_menu_zero_slots=len(unique),inside_recovery_counts=np.bincount(z[s],minlength=3).tolist(),
                    matched_brackets=len(idx),matched_inside_observed=int(both.sum()),matched_outside_observed=int(ext.sum()),
                    inside_only=int((both&~ext).sum()),outside_only=int((~both&ext).sum()),
                    runs=len(np.unique((p['raw_run_id'] if adj=='raw_adjacent' else p['run_id'])[q])))
            results[tag+'_'+span]=out
    return results
if __name__=='__main__':main()
