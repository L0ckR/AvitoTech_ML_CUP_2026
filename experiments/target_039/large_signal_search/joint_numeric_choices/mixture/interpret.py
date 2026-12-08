"""Same-dose comparisons, frozen constant-gate intervention and fit-only mode profiles."""
import json
import numpy as np
from . import run


def main():
    run.native_cache=run.native();data=run.make_data()
    archive=np.load(run.WORK/'models.npz');tau=float(archive['tau'])
    official=json.loads((run.HERE/'official.json').read_text());dose=official['prior_doses']['joint']
    train=run.subset(data,'fit');x=train['x'];length=np.diff(train['off'])
    mass=1./(len(length)*np.repeat(length,length))
    profiles={};means={}
    for arm in ('joint','marginal'):
        q=archive[arm];scores,p,theta,_=run.terms(q,train,4,tau)
        personal=train['x']@theta
        rms=np.sqrt(mass@(personal**2));means[arm]=p.mean(0)
        r=x[:,:5].T@(mass[:,None]*personal)
        profiles[arm]=dict(frequency=p.mean(0).tolist(),numeric_residual_rms_by_expert=rms.tolist(),
           correlation_global_percentile_x_expert=(r/(np.sqrt(mass@(x[:,:5]**2))[:,None]*rms[None,:])).tolist(),
           mean_gate_max=float(p.max(1).mean()),mean_gate_entropy=float(-(p*np.log(p)).sum(1).mean()))
    result={}
    for tag in data['masks']:
        w=run.subset(data,tag);ng=len(w['v'])
        ref=run.forecast(tau*w['b'][:,None],np.ones((ng,1)),w)
        base=run.assess(w['b'].astype('f4'),w['f'],w['item'],w['y']);scores={}
        for arm,parameters in (('joint',archive['joint']),('marginal',archive['marginal'])):
            s,p,_,_=run.terms(parameters,w,4,tau)
            for k,gp in [('fitted',p),('constant',np.tile(means[arm],(ng,1)))]:
                val=run.forecast(s,gp,w);coeff=np.log(val/ref)
                rank=run.assess((w['b']+dose*coeff).astype('f4'),w['f'],w['item'],w['y'],run.official_scorer())
                scores[arm+'_'+k]=rank
        out={a:run.compare(r,base,w['y']) for a,r in scores.items()}
        for k in ('fitted','constant'):out['joint_minus_marginal_'+k]=run.compare(scores['joint_'+k],scores['marginal_'+k],w['y'])
        result[tag]=out
    run.save('interpretation.json',dict(fit_mode_profiles=profiles,common_dose=dose,results=result,
        status='Matched-dose attribution; constant-gate intervention specified after primary results, without fitting or tuning.'))


if __name__=='__main__':main()
