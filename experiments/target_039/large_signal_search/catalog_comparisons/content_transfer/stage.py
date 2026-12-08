"""Rebuild source triples, create outcome-blind late pairs, and enumerate official edges."""
import ctypes
import json
import subprocess
from pathlib import Path
import numpy as np
from ...sequential_transducer.data import ROOT,vectors
from ...audience_likelihood.stage import WORK as PROJECTIONS,BANK
from ..agent.stage import ar,WORK as EXACT
from ..agent.market import HERE as PREV

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-catalog-content-transfer')
CUT=1789156736
D=33;H=14

def library():
    so=WORK/'kernel.so'
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-fopenmp','-shared','-fPIC',str(HERE/'kernel.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    lib.edges.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*7+[ctypes.c_int,ctypes.c_int,ctypes.c_void_p];lib.edges.restype=ctypes.c_int
    lib.build.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*19;lib.build.restype=None
    return lib

def ptr(v):return ctypes.c_void_p(v.ctypes.data)

def make_features(lib,pairs,q,v,pcs):
    n=len(pairs)
    common=np.zeros((n,D),'f4');real=np.zeros((n,H),'f4');sham=np.zeros((n,H),'f4');check=np.zeros((n,2),'f4')
    inp=[pairs,q['iid'],q['idx'],q['cat'],q['x'],q['rank2'],q['off'],q['uid'],q['user'],
        q['hid'],q['hidx'],q['hcat'],q['hlen'],v,pcs,common,real,sham,check]
    assert all(a.flags['C_CONTIGUOUS'] for a in inp)
    lib.build(n,*map(ptr,inp))
    assert np.isfinite(common).all() and np.isfinite(real).all() and np.isfinite(sham).all()
    return common,real,sham,check

def edge_pairs(lib,q,vec,select,limit,capacity):
    nf=len(select);ix=np.empty((capacity,3),'i4');args=[q['off'],q['iid'],q['idx'],q['cat'],q['pos'],select,vec]
    cnt=lib.edges(nf,*map(ptr,args),int(limit),capacity,ptr(ix))
    assert 0<=cnt<=capacity
    return np.ascontiguousarray(ix[:cnt])

def collect():
    WORK.mkdir(exist_ok=True);lib=library();rows=ar(EXACT,'market');docf=ar(BANK,'source-feed')
    triples=rows[np.argsort(docf[rows[:,7]],kind='stable')]
    triofeed=docf[triples[:,7]];uid=ar(BANK,'source-uid')
    source_lookup=np.full(docf.max()+1,-1,'i4');source_lookup[docf]=np.arange(len(docf),dtype='i4')
    stages={name:[] for name in ('source','blind','val')};asym=[0,0,0,0]
    original=np.load(EXACT/'groups.npz');valedges=original['edges'][:,2];valfeed=original['f'][original['offset'][:-1]]
    for split in ('train','val'):
        vec=vectors(split);pcs=ar(PROJECTIONS,split+'-item')
        for part,p in enumerate(sorted((ROOT/split).glob('[0-9][0-9][0-9]'))):
            q={k:ar(p,k) for k in ('feed','iid','idx','cat','pos','x','rank2','uid','user','hid','hidx','hcat','hlen','target','timestamp')}
            q['off']=ar(p,'offset').astype('i4');feed=q['feed'];owner=np.repeat(np.arange(len(feed),dtype='i4'),np.diff(q['off']))
            batches={}
            if split=='train':
                # Early snapshots are the only source used to fit the pair models.
                idxf=np.flatnonzero(q['timestamp']<=CUT)
                lo,hi=[np.searchsorted(triofeed,feed[idxf],side=d) for d in ('left','right')]
                m=hi>lo;fst=idxf[m];lt=lo[m];ht=hi[m]
                loc=np.repeat(fst,ht-lt)
                ix=np.repeat(lt,ht-lt)+np.arange(len(loc))-np.repeat(np.cumsum(ht-lt)-(ht-lt),ht-lt)
                rr=triples[ix]
                big=120000000
                key=owner.astype('i8')*big+q['iid'];order=np.argsort(key)
                target=loc.astype('i8')[:,None]*big+rr[:,:3]
                itemidx=order[np.searchsorted(key[order],target)]
                assert np.array_equal(key[itemidx],target) and np.all(q['target'][itemidx]==[1,0,0])
                pp=np.repeat(loc,2);a=np.repeat(itemidx[:,0],2);b=itemidx[:,1:3].ravel()
                flip=q['iid'][a]>q['iid'][b]
                p0=np.column_stack((pp,np.where(flip,b,a),np.where(flip,a,b))).astype('i4')
                types=np.tile(np.array([1,0],'i4'),len(loc))
                batches['source']=(p0,types)
                if len(rr):
                    pos=q['pos'][itemidx]
                    # Could P itself be the close skip and C the matched winner under the same restrictions?
                    rev=(np.sign(pos[:,0]-pos[:,1])==np.sign(pos[:,2]-pos[:,1]))&(np.abs(np.abs(pos[:,0]-pos[:,1])-np.abs(pos[:,2]-pos[:,1]))<=3)
                    asym[0]+=len(rr);asym[1]+=int(rev.sum())
                docs=source_lookup[q['feed'].clip(max=len(source_lookup)-1)];docs[q['feed']>=len(source_lookup)]=-1
                # Uniform 1/8 UID hash sample of all late known donors, including menus without matched triples.
                us=q['uid'].astype('u8')
                select=((q['timestamp']>CUT)&(docs>=0)&(((us*np.uint64(11400714819323198485))>>np.uint64(61))==0)).astype('u1')
                pp=edge_pairs(lib,q,vec,select,True,len(feed))
                asym[2]+=int(select.sum());asym[3]+=len(pp)
                yy=q['target'][pp[:,1:]]
                valid=yy.sum(1)==1
                batches['blind']=(np.ascontiguousarray(pp[valid]),np.ones(valid.sum(),'i4'))
            else:
                nmax=int(valedges[np.searchsorted(valfeed,feed)].sum())
                pp=edge_pairs(lib,q,vec,np.ones(len(feed),'u1'),False,nmax+1)
                assert len(pp)==nmax
                batches['val']=(pp,np.ones(nmax,'i4'))
            for tag,(pp,typ) in batches.items():
                ff,a,b=pp.T;ids=q['iid'];pos=q['pos'];y=q['target'];tm=q['timestamp'];us=q['uid']
                common,real,sham,check=make_features(lib,pp,q,vec,pcs)
                reached=np.zeros(len(pp),'i4')
                if tag!='val':
                    at=np.maximum.reduceat(np.where(y>0,pos,-1),q['off'][:-1])
                    reached=(at[ff]>np.maximum(pos[a],pos[b])).astype('i4')
                matrix=np.column_stack((feed[ff],ids[a],ids[b],y[a],y[b],typ,pos[a],pos[b],us[ff],tm[ff],reached)).astype('i4')
                stages[tag].append((matrix,common,real,sham,check))
            if part%128==127:print(split,part+1,flush=True)
    for tag,parts in stages.items():
        a=np.concatenate([x[0] for x in parts]);common,real,sham,check=[np.concatenate([x[k] for x in parts]) for k in range(1,5)]
        np.savez(WORK/(tag+'.npz'),meta=a,common=common,real=real,sham=sham,check=check)
        print(tag,len(a),flush=True)
    src=np.load(WORK/'source.npz');held=np.load(WORK/'blind.npz')
    assert not np.intersect1d(src['meta'][:,8],held['meta'][:,8]).size
    assert src['meta'][:,9].max()<held['meta'][:,9].min()
    clean=held['meta'];trainids=np.unique(src['meta'][:,1:3]);fresh=~np.isin(clean[:,1:3],trainids).any(1)
    out=dict(early_triples=asym[0],geometry_would_also_allow_reverse_winner=asym[1],
             sampled_late_buyers_without_using_target=asym[2],late_menus_with_a_chosen_blind_pair=asym[3],
             independent_close_pairs=len(clean),independent_close_pairs_two_new_ids=int(fresh.sum()),
             reached_pairs=int(clean[:,10].sum()),two_new_and_reached=int((fresh&(clean[:,10]>0)).sum()),known_uid_overlap=0,
             early_pair_max_time=int(src['meta'][:,9].max()),held_pair_min_time=int(clean[:,9].min()),
             shared_anchor_differs_from_endpoint_top_given_two=float(np.mean(held['check'][held['check'][:,0]>=2,1])),
             distinct_real_and_sham_features=int((np.abs(held['real']-held['sham']).max(1)>1e-6).sum()))
    (HERE/'inventory.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':collect()
