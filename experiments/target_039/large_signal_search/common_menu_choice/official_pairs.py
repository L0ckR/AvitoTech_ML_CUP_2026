"""Independent within-slate topic-choice witness under balanced incumbent odds and supply."""
import json
import numpy as np
from scipy.special import softmax
from .data import HERE,WORK
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import FIT_END,TUNE_END,components
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply as release

def main():
    rr,_,_,bs,_=baselines();key,old,rec=arrays('val');assert key.equals(rr.select('feed_id','item_id').cast(key.schema))
    f,y,t=[rr[k].to_numpy() for k in ['feed_id','target','timestamp']];st,ns=components(f);d=np.load(WORK/'val.npz');z=d['topic']
    receipt=json.loads((HERE.parent/'exact_covisits/recent/submission.json').read_text());base=release(bs['choice_release'],old,rec,f,receipt['calibration']);signals=dict(np.load(WORK/'val-scores.npz'))
    report={};draw=lambda v:((v>0)+.5*(v==0))
    for w,mask in [('early',(t[st]>FIT_END)&(t[st]<=TUNE_END)),('late',t[st]>TUNE_END)]:
        records={'all_themes':[],'same_category':[]}
        for row in np.flatnonzero(mask):
            a,n=st[row],ns[row];sl=slice(a,a+n);nodes,idx=np.unique(z[sl],return_inverse=True);m=len(nodes);size=np.bincount(idx);labels=np.bincount(idx,weights=y[sl]);p=np.bincount(idx,weights=softmax(base[sl].astype(float)))
            lo,hi=np.triu_indices(m,1);ok=(nodes[lo]>=0)&(nodes[hi]>=0)&(np.abs(np.log(p[lo]/p[hi]))<=.2)&(np.abs(np.log(size[lo]/size[hi]))<=.35)
            # Strict structural criteria are fixed before looking at binary outcomes. Keep decisions with one realized winner.
            ok &= ((labels[lo]>0)^(labels[hi]>0))
            if not np.any(ok):continue
            group_scores={k:np.bincount(idx,weights=v[sl])/size for k,v in signals.items()};group_scores['incumbent']=p
            for name,g in [('all_themes',ok),('same_category',ok&(nodes[lo]//64==nodes[hi]//64))]:
                if not g.any():continue
                l,h=lo[g],hi[g];sgn=np.where(labels[l]>0,1,-1)
                records[name].append((len(l),{k:float(draw((v[l]-v[h])*sgn).mean()) for k,v in group_scores.items()}))
        report[w]={}
        for name,vals in records.items():
            report[w][name]=dict(feeds=len(vals),pairs=int(sum(n for n,_ in vals)),accuracy_equal_feed_weights={k:float(np.mean([v[k] for n,v in vals])) for k in vals[0][1]} if vals else {})
    (HERE/'strict-official.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
if __name__=='__main__':main()
