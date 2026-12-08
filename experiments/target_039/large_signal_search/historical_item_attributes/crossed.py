"""Between-buyer stability of a contrast between the same two actual shown listings."""
import json
from pathlib import Path
import numpy as np

from ..supervised_item_identity.trajectory_choice.data import load,filehash,WORK

HERE=Path(__file__).resolve().parent
NAMES=('early-same','early-diff','late-same','late-diff')


def correlate(a,b):
    # Center within the comparison set to avoid conflating field levels with covariation.
    left=a-a.mean(axis=0);right=b-b.mean(axis=0)
    den=np.sqrt((left*left).sum(axis=0)*(right*right).sum(axis=0))
    return [None if d<1e-7 else float(c/d) for c,d in zip((left*right).sum(0),den)]


def rates(num,den):
    return [None if int(y)==0 else float(x/y) for x,y in zip(np.asarray(num),np.broadcast_to(den,(5,)))]


def summarize(d1,d2,sham,eligible,x1,x2):
    # Exact differences are computed in F64 from the original F32 fields. Zero is literal equality.
    a,b,control=d1[eligible],d2[eligible],sham[eligible]
    left,right=x1[eligible],x2[eligible]
    valid=(a!=0)&(b!=0);nullvalid=(a!=0)&(control!=0)
    return dict(compared_quartets=len(a),same_item_numeric_equal=np.mean(left==right,axis=(0,1)).tolist(),
           same_item_mean_absolute_difference=np.mean(np.abs(left-right),axis=(0,1)).tolist(),
           both_buyers_distinguish_ads=valid.sum(0).tolist(),both_buyers_tie=np.sum((a==0)&(b==0),axis=0).tolist(),
           exactly_same_signed_A_minus_B=np.mean(a==b,axis=0).tolist(),
           sign_agreement_if_both_distinguish=rates(np.sum((a*b>0)&valid,axis=0),valid.sum(0)),
           placebo_sign_agreement_if_both_distinguish=rates(np.sum((a*control>0)&nullvalid,axis=0),nullvalid.sum(0)),
           pearson_signed_A_minus_B=correlate(a,b),placebo_pearson_signed_A_minus_B=correlate(a,control))


def run():
    results={}
    for j,name in enumerate(NAMES):
        z=load(name);r=z['roster'];assert (r[:,0]<r[:,1]).all()
        m=len(r); x=z['x'].astype('f8').reshape(m,4,5)
        cats=z['cat'].reshape(m,4).astype('i4'); uid=z['uid'][z['ctx']].reshape(m,4)
        ts=z['time'][z['ctx']].reshape(m,4).astype('i8')
        assert np.array_equal(uid[:,0],r[:,4]) and np.array_equal(uid[:,2],r[:,5])
        assert len(np.unique(uid[:,[0,2]]))==2*m
        lag=np.abs(ts[:,0]-ts[:,2])
        # The add-on stage does not read either buyer's response label or any official validation labels.
        x1=x[:,[0,1]];x2=x[:,[3,2]]
        d1=x1[:,0]-x1[:,1];d2=x2[:,0]-x2[:,1]
        rng=np.random.default_rng(43283+j)
        outputs={}
        for tag,selector in [('all',np.ones(m,bool)),('within_hour',lag<=3600),('after_day',lag>86400)]:
            picked=np.flatnonzero(selector)
            # Transfer buyer 2's experience from an unrelated pair drawn from the same ordered categories,
            # calendar period and two-buyer lag band. Isolated cells are excluded from both sides.
            band=np.digitize(lag[picked],[128,3600,86400,3*86400])
            period=ts[picked,2]//(3*86400)
            cells=np.stack((cats[picked,0],cats[picked,1],band,period),axis=1)
            _,inv=np.unique(cells,axis=0,return_inverse=True)
            order=np.argsort(inv,kind='stable')
            control=np.arange(m);included=np.zeros(m,bool)
            for group in np.split(picked[order],np.flatnonzero(np.diff(inv[order]))+1):
                if len(group)<2:continue
                v=rng.permutation(group);q=np.roll(v,1)
                # No shared buyer by construction. A pair-sharing listing is an invalid placebo for that row.
                ok=(r[v,0]!=r[q,0])&(r[v,1]!=r[q,1])&(r[v,0]!=r[q,1])&(r[v,1]!=r[q,0])
                control[v[ok]]=q[ok];included[v[ok]]=True
            outputs[tag]=dict(eligible_before_matching=len(picked),**summarize(d1,d2,d2[control],included,x1,x2))
        results[name]=dict(dataset_sha256=filehash(WORK/name/'dataset.json'),panels=outputs)
    (HERE/'crossed.json').write_text(json.dumps(dict(fields=['f1','f2','f3','f4','f5'],results=results),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run()
