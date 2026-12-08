"""Repeat learned pair-only swaps with classifier and calibration brought one period forward."""
import numpy as np
from .stage import ARCHIVE,VAL,COMMON,CONDITIONAL,WORK,save
from .evaluate import fit,center,GRID
from ..target_guided_updates.evaluate import assess,compare,official_scorer


def main():
    with np.load(ARCHIVE) as v:d={k:v[k] for k in ('f','i','y','b','off','fit','cal','early','late')}
    with np.load(VAL) as v:uid,ts=v['uid'],v['ts']
    size=np.diff(d['off']);aa,bb=np.load(WORK/'pairs.npy').T;b=d['b'];base=assess(b,d['f'],d['i'],d['y'])
    middle=np.sort(ts[d['fit']])[d['fit'].sum()//2]
    cal=d['fit']&(ts>=middle)
    train=d['fit']&(ts<middle)&~np.isin(uid,np.unique(uid[cal&(uid>0)]))
    assert ts[train].max()<ts[cal].min() and not np.intersect1d(uid[train&(uid>0)],uid[cal&(uid>0)]).size
    trainer={**d,'fit':train}
    x=np.load(WORK/'val.npy',mmap_mode='r');D=len(COMMON);E=len(CONDITIONAL)
    common,_=fit(x[:,:D],trainer)
    true,_=fit(x[:,:D+E],trainer); sh,_=fit(np.column_stack([x[:,:D],x[:,D+E:]]),trainer)
    scores={'conditional':true-common,'conditional_sham':sh-common,'common':common,
            'plain_kernel':x[:,COMMON.index('mean_half32')].astype('f8')}
    def rms(z):
        c=center(z.astype('f8'),d['off'])
        return np.sqrt(np.mean((np.add.reduceat(c*c,d['off'][:-1])/size)[train]))
    scale={k:rms(b)/rms(v) for k,v in scores.items()};scale['conditional_sham']=scale['conditional']
    pfeed=np.searchsorted(d['off'][1:],aa,side='right')
    r=base['rank'];dis=1/np.log2(r+1)
    ideal=np.r_[0,np.cumsum(1/np.log2(np.arange(size.max())+2))][np.add.reduceat(d['y'],d['off'][:-1]).astype('i4')].clip(1e-9)
    gain=(d['y'][bb].astype(float)-d['y'][aa])*(dis[aa]-dis[bb])/ideal[pfeed]
    old=b[aa]-b[bb]
    def flip(k,v):
        new=old+v*scale[k]*(scores[k][aa]-scores[k][bb])
        return old*new<0
    curve={k:[float(gain[cal[pfeed]&flip(k,v)].sum()/cal.sum()) for v in GRID] for k in scores}
    frozen={k:GRID[int(np.argmax(v))] for k,v in curve.items()}
    folds={}
    for name,sel in [('subsequent_2524',d['cal']),('early',d['early']),('late',d['late'])]:
        m=np.repeat(sel,size); ref=assess(b[m],d['f'][m],d['i'][m],d['y'][m])
        dd={}
        for k in scores:
            temp={}
            for label,a in [('own',frozen[k]),('same_dose',frozen['conditional'])]:
                hit=sel[pfeed]&flip(k,a);z=b.copy();z[aa[hit]]=b[bb[hit]];z[bb[hit]]=b[aa[hit]]
                after=assess(z[m],d['f'][m],d['i'][m],d['y'][m],official_scorer() if k=='conditional' and label=='own' else None)
                g=gain[hit];contrast=compare(after,ref,d['y'][m])
                assert abs(contrast['delta']-g.sum()/sel.sum())<2e-8
                temp[label]=dict(alpha=a,swaps=int(hit.sum()),helped=int((g>0).sum()),harmed=int((g<0).sum()),**contrast)
            dd[k]=temp
        folds[name]=dd
    save('earlier',dict(fit=int(train.sum()),cal=int(cal.sum()),fit_end=int(ts[train].max()),cal_start=int(ts[cal].min()),cal_end=int(ts[cal].max()),
                        grid=GRID,curves=curve,weights=frozen,folds=folds))
    print(frozen,{k:v['conditional']['own']['delta'] for k,v in folds.items()},flush=True)


if __name__=='__main__':main()
