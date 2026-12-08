"""Exact score swaps restricted to the previously generated, label-free, disjoint pairs."""
import json
import numpy as np
from .evaluate import GRID,center,pair_stats
from .stage import ARCHIVE,COMMON,CONDITIONAL,HERE,VAL,WORK,save
from ..target_guided_updates.evaluate import assess,compare,official_scorer


def source(d):
    x=np.load(WORK/'val.npy',mmap_mode='r')
    fit=json.loads((HERE/'fit.json').read_text());D=len(COMMON);E=len(CONDITIONAL)
    s={'plain_kernel':x[:,COMMON.index('mean_half32')],'plain_cosine':x[:,COMMON.index('cos_half32')],
       'coefficient':x[:,D+CONDITIONAL.index('coef_half32')],'coefficient_sham':x[:,D+E+CONDITIONAL.index('coef_half32')]}
    w={k:np.asarray(v['coef']) for k,v in fit['arms'].items()}
    for name,offset,key in [('conditional',D,'full'),('conditional_sham',D+E,'full_sham')]:
        raw=np.zeros(len(x))
        for a in range(0,len(x),100000):
            sl=slice(a,a+100000)
            raw[sl]=x[sl,:D]@(w[key][:D]-w['common'])+x[sl,offset:offset+E]@w[key][D:]
        s[name]=center(raw,d['off'])
    return {k:np.asarray(v,'f8')*fit['scales'][k] for k,v in s.items()}


def main():
    with np.load(ARCHIVE) as z:d={k:z[k] for k in ('f','i','y','b','off','fit','cal','early','late')}
    with np.load(VAL) as z:
        feed,uid,ts=(z[k] for k in ('feed','uid','ts'))
    np.testing.assert_array_equal(feed,d['f'][d['off'][:-1]])
    b=d['b'];p=np.load(WORK/'pairs.npy');aa,bb=p.T;n=np.diff(d['off'])
    cur=assess(b,d['f'],d['i'],d['y'])
    typ=np.searchsorted(d['off'][1:],aa,side='right')
    ds=b[aa]-b[bb]
    rr=cur['rank'];w=1/np.log2(1+rr)
    disc=np.r_[0.,np.cumsum(1/np.log2(np.arange(2,n.max()+2)))]
    ideal=disc[np.add.reduceat(d['y'],d['off'][:-1]).astype(int)].clip(1e-9)
    gain=((d['y'][bb].astype(float)-d['y'][aa])*(w[aa]-w[bb]))/ideal[typ]
    # Under pessimistic ties, ordered rows with the same original score can change internal blocks.
    # Official reevaluation is used below for every reported selected outer contrast.
    sig=source(d);z={k:v[aa]-v[bb] for k,v in sig.items()}
    def flipped(k,dose):return ds*(ds+dose*z[k])<0
    def calc(k,dose,sel):
        hit=sel[typ]&flipped(k,dose)
        ans=gain[hit]
        return dict(swaps=int(hit.sum()),affected_slates=int(len(np.unique(typ[hit]))),helped=int((ans>0).sum()),
                    harmed=int((ans<0).sum()),neutral=int((ans==0).sum()),delta=float(ans.sum()/sum(sel)),
                    oracle_selected=float(ans[ans>0].sum()/sum(sel)))
    def choose(k,sel):
        curve=[calc(k,a,sel)['delta'] for a in GRID];return GRID[int(np.argmax(curve))]
    qglob=json.loads((HERE/'official.json').read_text())['selected'];data={}
    reg={k:v for k,v in d.items() if k in ('fit','cal','early','late')}
    half=np.sort(ts[reg['fit']])[int(reg['fit'].sum())//2]
    older=reg['fit']&(ts<half);later=reg['fit']&(ts>=half)
    match=older&~np.isin(uid,np.unique(uid[later&(uid>0)]))
    fixed={k:choose(k,reg['cal']) for k in z}
    oldcal={k:choose(k,match) for k in ['coefficient','coefficient_sham','plain_kernel','plain_cosine']}
    for tag,sel in [('older_fit_check',later),('cal',reg['cal']),('early',reg['early']),('late',reg['late'])]:
        m=np.repeat(sel,n);gg=gain[sel[typ]]
        row={'feeds':int(sel.sum()),'pairs':int(sel[typ].sum()),'oracle_any':float(gg[gg>0].sum()/sel.sum()),'arms':{}}
        ref=assess(b[m],d['f'][m],d['i'][m],d['y'][m])
        for k in z:
            partner=k.replace('_sham',''); vals={}
            for label,alpha in [('global_weight',qglob[k]),('pairs_weight',fixed[k]),('same_pairs_weight',fixed[partner]),
                                ('fixed_eighth',.125),('older_weight',oldcal.get(k,0))]:
                info=calc(k,alpha,sel);hit=sel[typ]&flipped(k,alpha)
                if tag in ('early','late') and label in ('global_weight','pairs_weight','same_pairs_weight') and k in ('conditional','conditional_sham','coefficient','coefficient_sham'):
                    s=b.copy();s[aa[hit]]=b[bb[hit]];s[bb[hit]]=b[aa[hit]]
                    actual=assess(s[m],d['f'][m],d['i'][m],d['y'][m],official_scorer() if k=='coefficient' and label=='pairs_weight' else None)
                    info['exact']=compare(actual,ref,d['y'][m])
                    assert abs(info['exact']['delta']-info['delta'])<2e-8
                vals[label]=dict(alpha=alpha,**info)
            row['arms'][k]=vals
        data[tag]=row
    save('pairs',dict(grid=GRID,global_weights={k:qglob[k] for k in z},protected_pair_weights=fixed,
            old_calibration_feeds=int(match.sum()),old_check_feeds=int(later.sum()),old_calibration_end=int(ts[match].max()),
            old_check_begin=int(ts[later].min()),old_weights=oldcal,periods=data))
    print(fixed,oldcal,flush=True)
    for k in ('early','late'):
        print(k,{a:round(x['pairs_weight']['delta'],7) for a,x in data[k]['arms'].items()},flush=True)


if __name__=='__main__':main()
