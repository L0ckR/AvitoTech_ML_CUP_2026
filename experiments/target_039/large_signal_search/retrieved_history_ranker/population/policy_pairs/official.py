"""Transfer only the source-trained frequency component to pre-registered official pairs."""
import json
import numpy as np

from .fit import HERE, average, direction
from .source import OUT
from ..build import atomic_json
from ..readout import inputs, DOSES
from ... import evaluate as parent_eval
from ....target_guided_updates.evaluate import assess

BANDS=('1_to_5','6_to_10','11_to_20','21_to_50','51plus')


def pairs(f,i,base,cat,co,off):
    n=np.diff(off);native=np.repeat(np.arange(len(n),dtype='i4'),n);by=np.lexsort((i,-base,f))
    rank=np.empty(len(i),dtype='i4');rank[by]=np.arange(len(i))-np.repeat(off[:-1],n)+1
    bins=np.searchsorted(np.array([5,10,20,50]),rank,side='left');order=np.lexsort((i,-base,co,cat,bins,f))
    br=(f[order][1:]!=f[order][:-1])|(bins[order][1:]!=bins[order][:-1])|(cat[order][1:]!=cat[order][:-1])|(co[order][1:]!=co[order][:-1])
    bounds=np.r_[0,np.flatnonzero(br)+1,len(order)];length=np.diff(bounds);where=np.arange(len(order));relative=where-np.repeat(bounds[:-1],length)
    selected=(relative%2==0)&(relative+1<np.repeat(length,length));a=order[selected];b=order[where[selected]+1]
    for field in (f,bins,cat,co):np.testing.assert_array_equal(field[a],field[b])
    assert np.unique(np.r_[a,b]).size==len(a)*2 and np.all(rank[a]<rank[b]);return a,b,bins[a],native[a],rank[b]-rank[a]


def metrics(source_score,off_score,base,d,a,b,band,local,exact):
    y=d['y']; uniq=y[a]!=y[b];ya=y[a].astype('f8');one=np.where(ya>.5,1.,-1.)
    original=(base[a]>base[b]).astype('f8')+.5*(base[a]==base[b]);original=np.where(ya>.5,original,1-original)
    af=source_score[a];bf=source_score[b];z=(af-bf)*one
    proposed=np.sign((off_score[a]-off_score[b])*one)*.5+.5
    x={}
    for name in ('cal','early','late'):
        wave=d[name][local];cond=uniq&wave
        for lab,m in [('all',np.ones(len(a),bool)),('no_covisits',~exact)]+[(s,band==j) for j,s in enumerate(BANDS)]:
            take=cond&m;feed=local[take]
            if not len(feed):continue
            _,inv,cnt=np.unique(feed,return_inverse=True,return_counts=True);w=1/cnt[inv]
            change=proposed[take]-original[take];sg=z[take];nonzero=sg!=0
            x[name+'-'+lab]=dict(fixed_pairs=int((wave&m).sum()),different_labels=int(take.sum()),feeds=len(cnt),
                feature_only_accuracy=average((sg>0)+.5*(sg==0),w),feature_only_informative=int(nonzero.sum()),
                feature_only_acc_if_informative=average(sg[nonzero]>0,w[nonzero]) if nonzero.any() else None,
                old_accuracy=average(original[take],w),corrected_accuracy=average(proposed[take],w),
                delta_accuracy=average(change,w),helped=int((change>0).sum()),hurt=int((change<0).sum()))
    return x


def main():
    d,_,__,base,x,cat=inputs();off=d['off'];n=np.diff(off);f=d['f'];i=d['i'];y=d['y']
    a,b,band,local,gap=pairs(f,i,base,cat,x[:,9]>0,off);co=x[a,9]>0
    np.savez(OUT/'official-pairs.npz',first=a,second=b,position_bin=band,local=local)
    rowm={k:np.repeat(d[k],n) for k in ('cal','early','late')};zbase=parent_eval.standardized(base,off)
    def nd(score,m):return assess(score[m],f[m],i[m],y[m])['ndcg']
    ref={k:nd(base,m) for k,m in rowm.items()};w=dict(np.load(OUT/'source-weights.npz'))
    arms={'shared':w['shared'],'real':w['real'],'sham':w['sham'],'real_production':w['real_production'],
          'real_minus_shared':w['real']-w['shared'],'sham_minus_shared':w['sham']-w['shared']}
    report=dict(rank_bins=BANDS,source_effect='only six frequency and within-feed-rank coordinates, nuisance/covisits excluded at serving',
                calibration_grid=DOSES,official_pairs=int(len(a)),incumbent_parent_public=parent_eval.PUBLIC,
                rank_gaps=np.percentile(gap,[0,25,50,75,100]).tolist(),direction={},arms={})
    for wave in rowm:
        take=d[wave][local] & (y[a]!=y[b]);owner=local[take];_,inv,count=np.unique(owner,return_inverse=True,return_counts=True)
        v=(x[a[take],:3]-x[b[take],:3])*np.where(y[a[take]]>.5,1.,-1.)[:,None]
        report['direction'][wave]=direction(v,1/count[inv])
    for name,coef in arms.items():
        signal=x[:,:6]@coef
        def pred(dose):return base if dose==0 else (zbase + dose*signal).astype('f4')
        curve=[float((nd(pred(dose),rowm['cal'])-ref['cal']).mean()) for dose in DOSES];dose=DOSES[int(np.argmax(curve))];applied=pred(dose)
        perf={}
        for k,m in rowm.items():
            v=nd(applied,m)-ref[k];perf[k]=dict(feeds=len(v),delta=float(v.mean()),helped=int((v>1e-12).sum()),hurt=int((v< -1e-12).sum()),
                fixed_one_eighth=float((nd(pred(1/8),m)-ref[k]).mean()))
        report['arms'][name]=dict(dose=dose,cal_curve=curve,ndcg=perf,matched_pairs=metrics(signal,applied,base,d,a,b,band,local,co))
    atomic_json(HERE/'official.json',report);print('official report complete',flush=True)

if __name__=='__main__':main()
