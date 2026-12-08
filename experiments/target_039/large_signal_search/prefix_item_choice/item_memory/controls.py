import json
import numpy as np
from .stage import HERE,WORK,SUP,SOURCE
from .evaluate import COV,components,baselines,arrays,apply,ranked_metrics,FIT_END,TUNE_END,combine

def main():
    z=np.load(WORK/'scored.npz');d,fit,_,archive,_=baselines()
    f,i,y,t=[d[k].to_numpy() for k in ('feed_id','item_id','target','timestamp')]
    k,old,new=arrays('val');assert k.cast(d.select('feed_id','item_id').schema).equals(d.select('feed_id','item_id'))
    b=apply(archive['choice_release'],old,new,f,json.loads((COV/'submission.json').read_text())['calibration'])
    ok=z['covered'];freq=[ok.astype(float),np.log1p(z['degree'])]
    direct=z['direct']*ok;peer=z['peer'][:,1];pool=z['pool']
    designs={'frequency':freq,'frequency_and_item':freq+[direct],'item_alone':[direct],
      'frequency_and_analogs':freq+[pool,peer],'frequency_item_and_centroid':freq+[direct,pool],
      'frequency_item_and_matched_top3':freq+[direct,peer],'frequency_and_item_minus_matched_top3':freq+[direct-peer],
      'all':freq+[direct,pool,peer]}
    scores={};weights={}
    for k,inputs in designs.items():scores[k],weights[k]=combine(b.astype(float),inputs,y,fit,f)
    results={}
    for w,m in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ff,ii,yy=f[m],i[m],y[m];nd0,top0=ranked_metrics(b[m],ff,ii,yy);rows={}
        for k,s in scores.items():
            nd,top=ranked_metrics(s[m],ff,ii,yy)
            rows[k]=dict(delta=float((nd-nd0).mean()),first_fixed=int(((yy[top]>0)&(yy[top0]==0)).sum()),
                         first_lost=int(((yy[top]==0)&(yy[top0]>0)).sum()))
        results[w]=rows
    check=json.loads((HERE/'results.json').read_text())
    for w,rs in results.items():assert abs(rs['all']['delta']-check['waves'][w]['scores']['common']['delta'])<1e-12
    print(results,flush=True);(HERE/'controls.json').write_text(json.dumps(dict(weights=weights,waves=results),indent=2)+'\n')
if __name__=='__main__':main()
