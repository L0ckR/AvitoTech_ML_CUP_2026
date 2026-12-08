"""Separate an ordinary production-student transfer from the incremental effect of distillation."""
import numpy as np
import polars as pl

from .stage import ARCHIVE,OFFICIAL,WORK,PARENT,T,save
from ..fit import distribution,measures
from .....metric_calibrated_training.policy.method import segment_indices
from .....target_guided_updates.evaluate import assess,compare,official_scorer

ARMS=('hard','real','sham')
GRID=(0.,1/32,1/16,1/8,1/4,1/2)


def score_source():
    menu=np.load(PARENT/'roster.npy');off=np.load(PARENT/'offset.npy')
    masks=menu[:,7]==2;rows=np.repeat(masks,np.diff(off));length=np.diff(off)[masks]
    ptr=np.r_[0,length.cumsum()];gp=np.repeat(np.arange(len(length)),length)
    y=np.load(PARENT/'label.npy')[rows];win=np.flatnonzero(y)
    qt={arm:np.load(WORK/('target-'+arm+'.npy'))[rows] for arm in ('real','sham')}
    tv=.5*np.add.reduceat(abs(qt['real']-qt['sham']),ptr[:-1]);scores={k:np.load(WORK/('held-'+k+'.npy')) for k in ARMS}
    arms={};ranks={}
    for k,s in scores.items():
        q,_=distribution(s/T,ptr,gp);assert np.isfinite(q).all()
        rank=1+np.add.reduceat((s>=s[win][gp]).astype('i4'),ptr[:-1])-1
        ranks[k]=rank
        tab=measures(s,ptr,gp,y);p,_=distribution(s,ptr,gp)
        tab['kl_from_true_at_T']=float(np.mean(np.add.reduceat(qt['real']*(np.log(qt['real'])-np.log(q)),ptr[:-1])))
        tab['kl_from_sham_at_T']=float(np.mean(np.add.reduceat(qt['sham']*(np.log(qt['sham'])-np.log(q)),ptr[:-1])))
        sub=tv>=np.quantile(tv,.75)
        tab['source_largest_teacher_difference_quartile']={'n':int(sub.sum()),'mrr':float(np.mean(1/rank[sub])),
            'nll':float((-np.log(p[win[sub]])).mean()),'top1':int((rank[sub]==1).sum())}
        arms[k]=tab
    contrasts={}
    for other in ('hard','sham'):
        a,b=ranks['real'],ranks[other]
        contrasts['real_minus_'+other]={'top1_helped':int(np.sum((a==1)&(b!=1))),
            'top1_hurt':int(np.sum((b==1)&(a!=1))),'mrr_delta':float(np.mean(1/a-1/b))}
    def centered(a):
        return a-np.repeat(np.add.reduceat(a,ptr[:-1])/length,length)
    wt=1/(len(length)*np.repeat(length,length))
    target=centered((T*np.log(qt['real']/qt['sham'])).astype('f8'))
    student=centered((scores['real']-scores['sham']).astype('f8'))
    cross=wt@(target*student);tv2=wt@target**2;sv2=wt@student**2
    projection={'centered_logit_cosine':float(cross/np.sqrt(tv2*sv2)),
                'teacher_contrast_rms':float(np.sqrt(tv2)),'student_contrast_rms':float(np.sqrt(sv2)),
                'r2_for_undosed_student':float(1-(wt@((target-student)**2))/tv2)}
    save('held',{'teacher_total_variation_mean':float(np.mean(tv)),'arms':arms,'contrasts':contrasts,
                 'held_specific_contrast_direction':projection})


def main():
    score_source()
    d=dict(np.load(ARCHIVE));f,i,b,y,off=(d[k] for k in ('f','i','b','y','off'));sz=np.diff(off)
    keys=pl.read_parquet(OFFICIAL/'val-keys.parquet')
    np.testing.assert_array_equal(i,keys['item_id'].to_numpy());np.testing.assert_array_equal(f,keys['feed_id'].to_numpy())
    judge=official_scorer()
    pool={k:segment_indices(off,np.flatnonzero(d[k])) for k in ('fit','cal','early','late')}
    def center(s):
        return s-np.repeat(np.add.reduceat(s.astype('f8'),off[:-1])/sz,sz)
    x={k:center(np.load(WORK/('val-'+k+'.npy'))) for k in ARMS};base=center(b)
    rr,ptr=pool['fit'];length=np.diff(ptr);w=1/(len(length)*np.repeat(length,length))
    var=w@(base[rr]**2)
    output={'grid':GRID,'base_rms':float(np.sqrt(var)),'coverage':{k:{'rows':len(r),'menus':len(o)-1} for k,(r,o) in pool.items()}}
    for tag,arms in [('increment',{'hard':np.zeros(len(y),'f8'),'real':x['real']-x['hard'],'sham':x['sham']-x['hard']}),('whole',x)]:
        slopes={k:float(w@(value[rr]*base[rr])/var) for k,value in arms.items()}
        residual={k:v-slopes[k]*base for k,v in arms.items()}
        rms=np.sqrt(w@(residual['real'][rr]**2));scale=np.sqrt(var)/rms
        corrected={k:scale*q for k,q in residual.items()}
        def metric(k,period,a,verify=False):
            rows=pool[period][0]
            scores=(b[rows].astype('f8')+a*corrected[k][rows]).astype('f4')
            return assess(scores,f[rows],i[rows],y[rows],judge if verify else None)
        fixed={p:metric('hard',p,0,True) for p in ['cal','early','late']}
        cal={k:[float((metric(k,'cal',a)['ndcg']-fixed['cal']['ndcg']).mean()) for a in GRID] for k in ARMS}
        dose=GRID[int(np.argmax(cal['real']))];waves={}
        for period in ('early','late'):
            rows=pool[period][0];wave={'base':float(fixed[period]['ndcg'].mean())}
            for dose_name,alpha in [('selected',dose),('fixed_eighth',1/8)]:
                sc={k:metric(k,period,alpha,k=='real' and dose_name=='selected') for k in ARMS}
                wave[dose_name]={k:dict(ndcg=float(q['ndcg'].mean()),**compare(q,fixed[period],y[rows])) for k,q in sc.items()}
                for k in ['hard','sham']:
                    wave[dose_name]['real_minus_'+k]=compare(sc['real'],sc[k],y[rows])
            waves[period]=wave
        output[tag]=dict(weight=dose,scale=float(scale),slopes=slopes,calibrated_deltas=cal,waves=waves)
        print(tag,dose,[(p,waves[p]['selected']['real']['delta'],waves[p]['fixed_eighth']['real']['delta']) for p in waves],flush=True)
    save('ranking',output)

if __name__=='__main__':main()
