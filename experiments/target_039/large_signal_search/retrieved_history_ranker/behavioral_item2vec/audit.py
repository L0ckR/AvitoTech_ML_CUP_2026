"""Independent history-order and numerical SGD replay on a compact subset of actual train histories."""
import numpy as np
from . import data as ds
from . import train


def replay():
    # Remap raw source IDs densely; identity, repeats and event types remain unchanged.
    card=ds.source.read(ds.source.source.CARD)
    raw_meta=np.fromfile(ds.source.source.META,'i4',count=5*card['records'][0][0]).reshape(-1,5)
    md=raw_meta[:16].copy()
    n=int(md[-1,3]+md[-1,4])
    raw=np.fromfile(ds.source.source.ITEMS,'i4',count=n)
    typ=np.fromfile(ds.source.typed.TYPES,'u1',count=n)
    unique=np.unique(raw[raw>0])
    items=np.where(raw>0,np.searchsorted(unique,raw)+1,0).astype('i4')
    feeds=ds.source.arr('train',0,'feed')
    order=np.argsort(feeds)
    loc=order[np.searchsorted(feeds[order],md[:,2])]
    origin=np.ascontiguousarray(ds.source.arr('train',0,'hsource')[loc])
    loc=np.arange(len(md),dtype='i4')
    # Exclude every seventh exact ID to exercise the same out-of-vocabulary fallback.
    mapping=np.arange(len(unique)+1,dtype='i4')
    mapping[::7]=0
    rng=np.random.default_rng(6372)
    x=rng.uniform(-.2,.2,(len(mapping),ds.DIM)).astype('f4')
    ox=rng.uniform(-.1,.1,x.shape).astype('f4');bias=np.zeros(len(x),'f4')
    ref_x,ref_y,ref_bias=x.copy(),ox.copy(),bias.copy()
    noise=np.arange(1024,dtype='i4')%(len(unique)-1)+1
    state=np.array([22718623],'u8');s=int(state[0]); mask=(1<<64)-1
    stats=np.zeros(6,'i8');lr=np.float32(.064)
    fn=train.learner()
    rc=fn(2,len(md),*map(ds.addr,(md,items,typ,loc,origin,mapping)),len(mapping),None,None,None,0,
          None,*map(ds.addr,(x,ox,bias,noise)),len(noise),lr,ds.addr(state),ds.addr(stats),None,None)
    assert rc==0
    applied=0;context_words=0
    for ri,record in enumerate(md):
        off,length=record[3:]; history=items[off:off+length]
        for p in reversed(range(min(length,128))):
            key=int(history[p]);y=mapping[key]
            if (not y or typ[off+p]!=1 or origin[ri,p]!=1 or key in history[p+1:]):continue
            ctx=[]
            for item in history[p+1:min(p+17,128)]:
                j=mapping[item]
                if j and j not in ctx:
                    ctx.append(j)
                    if len(ctx)==4:break
            if not ctx:continue
            w=np.array([8,4,2,1][:len(ctx)],'f4');w/=w.sum()
            h=(w[:,None]*ref_x[ctx]).sum(axis=0);dh=np.zeros(ds.DIM,'f4')
            for repeat in range(6):
                t=y
                if repeat:
                    while t==y:
                        s^=s>>12;s^=(s<<25)&mask;s^=s>>27
                        value=(s*2685821657736338717)&mask
                        t=noise[(value>>32)&1023]
                logit=np.dot(h,ref_y[t])+ref_bias[t]
                z=np.clip(int((logit+8)*256+.5),0,4096)/256-8
                step=lr*(np.float32(repeat==0)-np.float32(1/(1+np.exp(-z))))
                dh+=step*ref_y[t]
                ref_y[t]+=step*h;ref_bias[t]+=step
            ref_x[ctx]+=w[:,None]*dh
            applied+=1;context_words+=len(ctx)
    errors=[float(np.max(np.abs(a-b))) for a,b in ((x,ref_x),(ox,ref_y),(bias,ref_bias))]
    if applied<50 or list(stats[4:])!=[applied,context_words] or int(state[0])!=s or max(errors)>2e-5:
        raise AssertionError((stats,applied,context_words,errors))
    out=dict(real_train_buyers=len(md),source_events=int(md[:,4].sum()),sgd_positives=applied,
             context_words=context_words,negative_updates=5*applied,maximum_abs_array_errors=errors,
             same_final_random_draw_state=True)
    ds.source.atomic_json(ds.HERE/'audit.json',out)
    print(out)


if __name__=='__main__':
    replay()
