"""Official full NDCG, with an identical matched control and fixed calibration period."""
import json
import numpy as np
import polars as pl
from .data import HERE, WORK, MENU
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import FIT_END,TUNE_END,BINS,components,official_scorer,transfer
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply
from ..cross_category_audience.evaluate import combine
from ..exact_covisits.audit.replay import gains

def main():
    val=np.load(MENU/'val.npz');raw,fit,_,archive,_=baselines()
    f,i,y,t=[raw[k].to_numpy() for k in ['feed_id','item_id','target','timestamp']]
    assert np.array_equal(f,val['feed'][val['row']]) and np.array_equal(i,val['item']) and np.array_equal(y,val['target'])
    keys,old,recent=arrays('val');assert keys.equals(raw.select('feed_id','item_id').cast(keys.schema))
    receipt=json.loads((HERE.parent/'exact_covisits/recent/submission.json').read_text())
    base=apply(archive['choice_release'],old,recent,f,receipt['calibration'])
    p=dict(np.load(WORK/'predictions.npz'));out={'two_period':base};weights={}
    common=['recency','mean_position']
    for k,names in [('recency_only',['recency']),('position_and_recency',common),
                    ('sequence_only',['clumps_real','alternation_real']),
                    ('real',common+['clumps_real','alternation_real']),('sham',common+['clumps_sham','alternation_sham'])]:
        out[k],weights[k]=combine(base.astype(float),[p[j] for j in names],y,fit,f)
    judge=official_scorer();bins=json.loads(BINS.read_text())['bins'];res={'weights':weights,'waves':{}}
    for wave,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff=f[mask];ii=i[mask];yy=y[mask];s,n=components(ff);r0,n0,_=gains(base[mask],ff,yy,ii);deep=(r0>30)&(yy>0);m={}
        np.testing.assert_allclose(n0.mean(),receipt['waves'][wave]['choice_release']['all']['ndcg'],atol=1e-12,rtol=0)
        for k,score in out.items():
            z=score[mask];r,nd,_=gains(z,ff,yy,ii)
            np.testing.assert_allclose(judge(pl.DataFrame(dict(feed_id=ff,target=yy,score=z)))['ndcg'],nd.mean(),atol=1e-12,rtol=0)
            delta=nd-n0; m[k]={'ndcg':float(nd.mean()),'delta':float(delta.mean()),'length_reweighted':float(transfer(delta,n,bins)),
                'improved':int((delta>1e-12).sum()),'harmed':int((delta< -1e-12).sum()),'deep_positive_to_top10':int(np.sum(deep&(r<=10)))}
        res['waves'][wave]={'feeds':len(n),'metrics':m}
    (HERE/'results.json').write_text(json.dumps(res,indent=2)+'\n');print(res['waves'],flush=True)

if __name__=='__main__':main()
