"""Hold temperature, application scale and regularization fixed when testing soft targets."""
import json
from .run import HERE,objective_fit,prep
def main():
    _,folds,_=prep();r=json.loads((HERE/'results.json').read_text());chosen=r['arms']['real']['best'];out={}
    for fixed,p in [('selected',chosen),('fixed_half',dict(chosen,alpha=.5,temperature=1.))]:
        out[fixed]={}
        for arm in ['real','sham','labels']:
            cfg=dict(p)
            if arm=='labels':cfg['alpha']=0.
            row={}
            for fold in folds:
                coef=objective_fit(fold['data'],cfg,arm);z=fold['design']@coef
                row[fold['tag']]=fold['calc'](z,cfg['scale'],True)
            out[fixed][arm]=row
    for f in folds:
        w=f['tag'];assert abs(out['selected']['real'][w]['delta']-r['arms']['real']['chosen'][w]['delta'])<1e-10
    (HERE/'isolation.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print({k:{m:[v[w]['delta'] for w in ['early','late']] for m,v in arms.items()} for k,arms in out.items()})
if __name__=='__main__':main()
