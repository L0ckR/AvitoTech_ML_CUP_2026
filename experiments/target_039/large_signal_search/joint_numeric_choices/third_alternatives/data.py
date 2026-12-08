"""Third-only numeric menus for opposite choices and full official slates."""
import ctypes
import json
from pathlib import Path
import subprocess

import numpy as np
from ...sequential_transducer.data import ROOT

HERE=Path(__file__).resolve().parent
WORK=Path('/tmp/avito-third-alternatives')
TRAJ=Path('/tmp/avito-supervised-item-identity/trajectory-choice')
TAGS=('early-same','early-diff','late-same','late-diff','late-same-near','late-diff-near')
BANK_END=1788739200
D=22


def ar(path,key):
    return np.load(path/(key+'.npy'),mmap_mode='r')


def ptr(x):return ctypes.c_void_p(x.ctypes.data)


def kernel():
    so=WORK/'kernel.so'
    if not so.exists() or so.stat().st_mtime < (HERE/'kernel.cpp').stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-shared','-fPIC',str(HERE/'kernel.cpp'),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so))
    lib.focal.argtypes=[ctypes.c_int,*([ctypes.c_void_p]*10)];lib.focal.restype=None
    lib.slate.argtypes=[ctypes.c_int,*([ctypes.c_void_p]*12)];lib.slate.restype=None
    return lib


def menu_profile(size,cc):
    counts=np.bincount(np.repeat(np.arange(len(size))*64,size)+cc,minlength=len(size)*64).reshape(-1,64)
    top=counts.argmax(1)
    frac=counts[np.arange(len(size)),top]/size
    return top,(frac*4).astype('i4').clip(max=3)


def build_bank():
    fields={k:[] for k in ('iid','cat','x','feed','size','uid')}
    for p in sorted((ROOT/'train').glob('[0-9][0-9][0-9]')):
        f=ar(p,'feed');size=ar(p,'size')
        m=(ar(p,'timestamp')<BANK_END)&(f%32==7)
        keep=np.repeat(m,size)
        for k in fields:
            fields[k].append(ar(p,k)[keep if k in ('iid','cat','x') else m])
    bank={k:np.concatenate(v) for k,v in fields.items()}
    bank['off']=np.r_[0,np.cumsum(bank['size'])].astype('i4')
    bank['top'],bank['frac']=menu_profile(bank['size'],bank['cat'])
    bank['scale']=np.maximum(bank['x'].std(0,dtype='f8'),.02).astype('f4')
    bank['groups']={}
    for cat in np.unique(bank['top']):
        for frac in range(4):
            m=(bank['top']==cat)&(bank['frac']==frac)
            ix=np.flatnonzero(m)
            if len(ix)<12:ix=np.flatnonzero(bank['top']==cat)
            if not len(ix):continue
            ix=ix[np.argsort(bank['size'][ix],kind='stable')]
            bank['groups'][cat,frac]=ix
    bank['any']=np.argsort(bank['size'],kind='stable')
    return bank


def substitute(feed,size,top,frac,uid,bank):
    out=np.empty(len(feed),'i4')
    for cat,q in np.unique(np.stack([top,frac],axis=1),axis=0):
        ids=np.flatnonzero((top==cat)&(frac==q))
        options=bank['groups'].get((cat,q),bank['any'])
        off=np.searchsorted(bank['size'][options],size[ids])
        narrow=min(12,len(options))
        left=np.minimum(np.maximum(off-narrow//2,0),len(options)-narrow)
        pos=(feed[ids].astype('u8')*np.uint64(11400714819323198485)>>np.uint64(36))%narrow
        chosen=options[left+pos.astype('i4')]
        own=(uid[ids]>0)&(uid[ids]==bank['uid'][chosen])
        if own.any():
            for ii in np.flatnonzero(own):
                pool=options[bank['uid'][options]!=uid[ids[ii]]]
                if not len(pool):pool=bank['any'][bank['uid'][bank['any']]!=uid[ids[ii]]]
                chosen[ii]=pool[np.argmin(abs(size[ids[ii]]-bank['size'][pool]))]
        out[ids]=chosen
    return out


def train_rows(bank,lib):
    pack={}; pieces=[]
    for name in TAGS:
        root=TRAJ/name
        x=ar(root,'x').reshape(-1,2,5);f=ar(root,'feed').reshape(-1,2)[:,0];items=ar(root,'item').reshape(-1,2)
        cats=ar(root,'cat').reshape(-1,2);time=ar(root,'time')[ar(root,'ctx').reshape(-1,2)[:,0]]
        pack[name]=(len(x),time)
        pieces.append((f,x,items,cats))
    feed,xf,ids,cat=(np.ascontiguousarray(np.concatenate(data)) for data in zip(*pieces))
    order=np.argsort(feed,kind='stable'); sorted_feed=feed[order]
    data={k:np.empty((len(feed),2,D),'f4') for k in ('real','sham')}
    done=np.zeros(len(feed),bool)
    for path in sorted((ROOT/'train').glob('[0-9][0-9][0-9]')):
        f=ar(path,'feed');l,r=np.searchsorted(sorted_feed,f),np.searchsorted(sorted_feed,f,side='right')
        g=np.repeat(np.arange(len(f)),r-l)
        if not len(g):continue
        ix=order[np.repeat(l,r-l)+np.arange(len(g))-np.repeat(np.r_[0,(r-l).cumsum()[:-1]],r-l)]
        assert np.array_equal(feed[ix],f[g])
        off,size,cc=[ar(path,k) for k in ['offset','size','cat']]
        top,frac=menu_profile(size,cc)
        used,inv=np.unique(g,return_inverse=True)
        donors=substitute(f[used],size[used],top[used],frac[used],ar(path,'uid')[used],bank)
        for k,gg,offset,item,cats,feat in [('real',g,off,ar(path,'iid'),cc,ar(path,'x')),
                                           ('sham',donors[inv],bank['off'],bank['iid'],bank['cat'],bank['x'])]:
            tmp=np.empty((len(ix),2,D),'f4')
            inp=[gg.astype('i4'),offset,item,cats,feat,ids[ix],cat[ix],xf[ix],bank['scale'],tmp]
            lib.focal(len(ix),*[ptr(a) for a in inp]);data[k][ix]=tmp
        assert not done[ix].any();done[ix]=True
    assert done.all()
    first=0
    for name,(n,time) in pack.items():
        np.savez(WORK/(name+'.npz'),time=time,**{k:a[first:first+n] for k,a in data.items()})
        first+=n


def validation(bank,lib):
    fields={k:[] for k in ['f','i','cat','x','ranks','real','sham']}
    for p in sorted((ROOT/'val').glob('[0-9][0-9][0-9]')):
        f,size,off,cc,ids,x=[ar(p,k) for k in ['feed','size','offset','cat','iid','x']]
        top,frac=menu_profile(size,cc);sub=substitute(f,size,top,frac,ar(p,'uid'),bank)
        real=np.zeros((len(x),D),'f4');sham=np.zeros_like(real)
        inp=[off,ids,cc,x,bank['scale'],sub,bank['off'],bank['iid'],bank['cat'],bank['x'],real,sham]
        lib.slate(len(f),*[ptr(a) for a in inp])
        for k,v in zip(fields,[np.repeat(f,size),ids,cc,x,ar(p,'rank2')/(2*np.repeat(size,size)[:,None]),real,sham]):
            fields[k].append(v)
    f,i=(np.concatenate(fields[k]) for k in ('f','i'))
    order=np.lexsort((i,f))
    for k,parts in fields.items():np.save(WORK/('val-'+k+'.npy'),np.concatenate(parts)[order])


if __name__=='__main__':
    WORK.mkdir(exist_ok=True)
    bank=build_bank();lib=kernel()
    (HERE/'bank.json').write_text(json.dumps(dict(menus=len(bank['size']),items=len(bank['x']),scale=bank['scale'].tolist(),
                                     prior_timestamp_exclusive=BANK_END),indent=2)+'\n')
    train_rows(bank,lib);validation(bank,lib)
