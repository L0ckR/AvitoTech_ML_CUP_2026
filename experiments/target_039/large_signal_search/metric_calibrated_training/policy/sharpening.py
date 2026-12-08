"""Post-fit diagnosis: infer only a score slope on the fit set. Sorting is unchanged."""
import json

import numpy as np

from .method import HERE, SEEDS, WORK, getlib, policy, save, segment_indices


def main():
    with np.load(WORK/'data.npz') as arch:d={k:arch[k] for k in arch.files}
    off=d['off'];size=np.diff(off);st=off[:-1]
    b=d['b'].astype('f8');center=b-np.repeat(np.add.reduceat(b,st)/size,size)
    fit=np.repeat(d['fit'],size)
    weight=np.repeat(1./size[d['fit']],size[d['fit']])
    x=center[fit];den=np.dot(weight*x,x)
    keys=d['f'][st];out={};lib=getlib()
    for j,(factor,experiment) in enumerate(json.loads((HERE/'metrics.json').read_text())['temps'].items()):
        tau=experiment['tau'];arms={}
        for arm,abr in experiment['arms'].items():
            delta=np.mean([np.load(WORK/f'{arm}-t{j}-{seed}.npy').astype('f8') for seed in SEEDS],axis=0)
            sig=delta[fit];coef=float(np.dot(weight*x,sig)/den)
            explained=float(coef**2*den/np.dot(weight*sig,sig))
            assert 1+coef>0
            detail={}
            for wave in ('cal','early','late'):
                groups=np.flatnonzero(d[wave]);rows,local=segment_indices(off,groups)
                vals=[]
                for run in range(4):
                    reward,_=policy(lib,(1+coef)*b[rows],d['y'][rows],local,keys[groups],tau,702119+run,16)
                    vals.append(float(reward.mean()))
                r=experiment['waves'][wave]
                suff=float(np.mean(vals)-r['expected_base'])
                allgain=r['expected_policy'][arm+'_unit']['improvement']
                detail[wave]=dict(sharpen_only_expected_delta=suff,learned_unit_expected_delta=allgain,remaining_expected_delta=allgain-suff)
            arms[arm]=dict(fit_slope=coef,optimizer_induced_scale=1+coef,fit_residual_variance_explained=explained,waves=detail)
        out[factor]=arms
    save('sharpening.json',out)


if __name__=='__main__':main()
