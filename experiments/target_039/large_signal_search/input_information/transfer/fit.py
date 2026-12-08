"""Equal-list-weight ListNet with preselected feature ridge; all fitting is early."""
import json
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from .stage import WORK,HERE,CURRENT
from ...metric_calibrated_training.policy.method import segment_indices,listnet
from ...target_guided_updates.evaluate import assess,compare,official_scorer

DOSES=[0.,.125,.25,.5,1.]
RIDGE=.04


def fit(x,base,y,off):
    rowsize=np.diff(off)
    groups=len(rowsize)
    w=1/(groups*np.repeat(rowsize,rowsize))
    scale=np.maximum(np.sqrt(w @ x.astype('f8')**2),.1)
    features=np.ascontiguousarray(x/scale,dtype='f8')
    def objective(coef):
        loss,grad=listnet(base+features@coef,y,off,1.)
        return loss.mean()+.5*RIDGE*(coef@coef),features.T@grad/groups+RIDGE*coef
    res=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',
                 options=dict(ftol=1.e-11,gtol=3.e-7,maxiter=100))
    assert res.success, res.message
    return res.x/scale


def uncertainty_control(x, feed):
    seed=np.random.default_rng(260319)
    unique,inv=np.unique(feed,return_inverse=True)
    sign=seed.choice(np.array([-1.,1.],'f4'),len(unique))
    return x*sign[inv,None]


def main():
    d=dict(np.load(CURRENT))
    data=np.load(WORK/'val.npy',mmap_mode='r')
    assert np.isfinite(data).all()
    b,y,f,i,off=[d[k] for k in ('b','y','f','i','off')]
    masks={k:segment_indices(off,np.flatnonzero(d[k])) for k in ('fit','cal','early','late')}
    train,g=masks['fit'];bt=b[train].astype('f8');yt=y[train]
    res=minimize_scalar(lambda beta:listnet(beta*bt,yt,g,1)[0].mean(),
                        bounds=(.25,25.),method='bounded')
    beta=float(res.x)
    assert res.success
    common=data[:,0].reshape(-1,12,3).sum(axis=2)
    np.testing.assert_allclose(common,data[:,1].reshape(-1,12,3).sum(axis=2),atol=2e-5,rtol=1e-5)
    common_w=fit(common[train],beta*bt,yt,g)
    common_score=(common@common_w)
    pred={'common':common_score/beta}
    weights={'common':common_w.tolist()}
    for arm,tag in enumerate(('real','matched')):
        # The three raw source-group contributions add to the exact same common
        # feature; remove that common component before the source-specific fit.
        z=data[:,arm]-np.repeat(common/3,3,axis=1)
        w=fit(z[train],beta*bt+common_score[train],yt,g)
        pred[tag+'_specific']=(z@w)/beta
        pred[tag+'_full']=pred[tag+'_specific']+pred['common']
        weights[tag]=w.tolist()
        if arm==0:
            sham=data[:,1]-np.repeat(common/3,3,axis=1)
            pred['matched_real_weights']=(sham@w)/beta
    delta=data[:,0]-data[:,1]
    for tag,z in [('real_identity_contrast',delta),('flipped_identity_contrast',uncertainty_control(delta,f))]:
        w=fit(z[train],beta*bt+common_score[train],yt,g)
        pred[tag]=(z@w)/beta;weights[tag]=w.tolist()
    judge=official_scorer()
    def evaluate(prediction,rows,scale,verify=False):
        score=(b[rows].astype('f8')+scale*prediction[rows]).astype('f4')
        return assess(score,f[rows],i[rows],y[rows],judge if verify else None)
    cal=masks['cal'][0];ref=evaluate(pred['common'],cal,0)
    out={'ridge':RIDGE,'base_temperature_inverse':beta,'weights':weights,'doses':DOSES,'calibration':{},'waves':{}}
    for arm,dd in pred.items():
        grid=[float((evaluate(dd,cal,a)['ndcg']-ref['ndcg']).mean()) for a in DOSES]
        out['calibration'][arm]={'deltas':grid,'selected':DOSES[int(np.argmax(grid))]}
    for tag in ('early','late'):
        rows,go=masks[tag]; yy=y[rows]
        ref=evaluate(pred['common'],rows,0,True)
        record={'feeds':len(go)-1,'candidates':len(yy),'positives':int(yy.sum()),
                'base_ndcg':float(ref['ndcg'].mean()),'arms':{},'control':{}}
        for arm,dd in pred.items():
            r={}
            for label,dose in [('selected',out['calibration'][arm]['selected']),('one_eighth',.125),('full',1.)]:
                trial=evaluate(dd,rows,dose,verify=(label=='selected' and arm=='real_specific'))
                r[label]=dict(dose=dose,ndcg=float(trial['ndcg'].mean()),**compare(trial,ref,yy))
            record['arms'][arm]=r
        for real,sham in [('real_specific','matched_specific'),('real_specific','matched_real_weights'),
                          ('real_full','matched_full'),('real_identity_contrast','flipped_identity_contrast')]:
            r={}
            for label,dose in [('selected',out['calibration'][real]['selected']),('one_eighth',.125),('full',1.)]:
                trial=evaluate(pred[real],rows,dose);control=evaluate(pred[sham],rows,dose)
                r[label]=dict(dose=dose,**compare(trial,control,yy))
            record['control'][real+'_vs_'+sham]=r
        out['waves'][tag]=record
    for k,v in out['waves'].items():
        print(k,[(a,v['arms'][a]['selected']['dose'],v['arms'][a]['selected']['delta'],v['arms'][a]['one_eighth']['delta']) for a in pred],flush=True)
    (HERE/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()
