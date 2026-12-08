"""Oracle gate for the exact predeclared pure two-seed corrections; direct score parity on held slates."""
import json
import numpy as np

from .data import val,WORK,HERE,TUNE_END,FIT_END,write
from .evaluate import NAMES,SEEDS,integration
from ..choice_expert.evaluate import ranked_metrics

def main():
    z=val()
    out={}
    for w,mask in [('early',(z['tt']>FIT_END)&(z['tt']<=TUNE_END)),('late',z['tt']>TUNE_END)]:
        f,i,y,b=[z[k][mask] for k in ['feed','it','y','base']]
        ref={s:z['archives'][s][mask] for s in SEEDS}
        orig=ranked_metrics(b,f,i,y)[0];variants={'base':orig};summary={}
        for tag in ['','gain-']:
            groups={s:{} for s in SEEDS}
            for s in SEEDS:
                for arm in NAMES:
                    prefix=tag if arm!='zero' else ''
                    groups[s][arm]=np.load(WORK/f'{prefix}pred-{s}-{arm}.npy')[mask]
            v=integration(b,ref,groups,f,i)
            saved=json.loads((HERE/(tag+'results.json')).read_text())[w]
            for key in ['both_pure_real','both_same_model_input']:
                n=ranked_metrics(v[key],f,i,y)[0]
                assert abs(n.mean()-saved['variants'][key]['ndcg'])<1e-12
                if key=='both_pure_real':
                    variants[tag+key]=n
                    delta=n-orig
                    summary[tag+'gate']=float(np.maximum(delta,0).mean())
            rawlog=b.astype(float)+sum((groups[s]['real'].astype(float)-groups[s]['zero'])/3 for s in SEEDS)
            nd=ranked_metrics(rawlog.astype('f4'),f,i,y)[0]
            summary[tag+'unmapped_raw_logit_delta']=float((nd-orig).mean())
        summary['perfect_choice_between_two_scales_and_base']=float((np.max(np.stack(list(variants.values())),axis=0)-orig).mean())
        out[w]=summary
    write(HERE/'opportunity.json',out);print(out,flush=True)
if __name__=='__main__':main()
