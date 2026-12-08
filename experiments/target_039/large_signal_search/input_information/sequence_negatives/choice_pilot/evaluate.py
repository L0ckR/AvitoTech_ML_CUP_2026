"""Transfer fixed production scores to complete randomized slates with an early calibration."""
import numpy as np
import polars as pl
from .data import ARCHIVE,WORK,write
from .official import contrast
from ....target_guided_updates.evaluate import assess,compare,official_scorer
from ....metric_calibrated_training.policy.method import segment_indices

DOSE=[0.,1/32,1/16,1/8,1/4]


def evaluate(work=WORK):
    d=dict(np.load(ARCHIVE));f,i,b,y,off=[d[k] for k in ('f','i','b','y','off')]
    keys=pl.read_parquet(WORK/'val-keys.parquet')
    for field,expected in [('feed_id',f),('item_id',i)]:np.testing.assert_array_equal(keys[field].to_numpy(),expected)
    groups={k:np.flatnonzero(d[k]) for k in ['fit','cal','early','late']}
    pools={k:segment_indices(off,g) for k,g in groups.items()}
    fit,fo=pools['fit'];size=np.diff(fo);nf=len(size)
    wt=1/(nf*np.repeat(size,size));bf=b[fit].astype('f8')
    center=np.repeat(np.add.reduceat(bf,fo[:-1])/size,size)
    scale=float(np.sqrt(wt@((bf-center)**2)))
    public=contrast(b.astype('f8'))
    source={k:np.load(work/f'val-{k}.npy') for k in ['real','sham','item']}
    raw={k:contrast(s.astype('f8')) for k,s in source.items()}
    common=np.sum(wt*public[fit]**2);assert common>0
    slope={k:float((wt*public[fit])@score[fit]/common) for k,score in raw.items()}
    resid={k:s-slope[k]*public for k,s in raw.items()}
    rms=float(np.sqrt(wt@(resid['real'][fit]**2)));assert rms>0
    factor=scale/rms
    corr={k:s*factor for k,s in resid.items()}
    corr['real_minus_sham']=corr['real']-corr['sham']
    corr['real_minus_item']=corr['real']-corr['item']
    def check(rows,pred,dose,verify=False):
        return assess((b[rows].astype('f8')+dose*pred[rows]).astype('f4'),f[rows],i[rows],y[rows],official_scorer() if verify else None)
    cal=pools['cal'][0];ref=check(cal,corr['real'],0)
    out={'grid':DOSE,'projection_slope':slope,'scale':scale,'source_real_residual_rms':rms,'common_scale_factor':factor,'fit_correction_rms':{k:float(np.sqrt(wt@(v[fit]**2))) for k,v in corr.items()},'calibration':{},'waves':{}}
    for k,s in corr.items():
        val=[float((check(cal,s,a)['ndcg']-ref['ndcg']).mean()) for a in DOSE]
        out['calibration'][k]={'deltas':val,'alpha':DOSE[int(np.argmax(val))]}
    count=np.diff(np.load(WORK/'neighbor-ptr.npy'))
    for wave in ['early','late']:
        r,wo=pools[wave];truth=y[r];ref=check(r,corr['real'],0,True)
        result={'feeds':len(wo)-1,'rows':len(r),'positives':int(truth.sum()),'base_ndcg':float(ref['ndcg'].mean()),
                'semantic_neighbors_one':int((count[r]>0).sum()),'positives_with_one':int(truth[count[r]>0].sum()),
                'semantic_neighbors_three':int((count[r]>=3).sum()),'positives_with_three':int(truth[count[r]>=3].sum()),'arms':{},'paired':{}}
        for k,v in corr.items():
            result['arms'][k]={}
            for tag,dose in [('chosen',out['calibration'][k]['alpha']),('one_eighth',.125)]:
                trial=check(r,v,dose,verify=k=='real' and tag=='chosen')
                result['arms'][k][tag]=dict(alpha=dose,ndcg=float(trial['ndcg'].mean()),**compare(trial,ref,truth))
        for alternative in ['sham','item']:
            result['paired'][alternative]={}
            for tag,dose in [('real_selected_equal',out['calibration']['real']['alpha']),('one_eighth',.125)]:
                top=check(r,corr['real'],dose);other=check(r,corr[alternative],dose)
                result['paired'][alternative][tag]=dict(alpha=dose,**compare(top,other,truth))
        out['waves'][wave]=result
        print(wave,[(k,z['chosen']['alpha'],z['chosen']['delta'],z['one_eighth']['delta']) for k,z in result['arms'].items()],flush=True)
    return out


if __name__=='__main__':write('evaluation',evaluate())
