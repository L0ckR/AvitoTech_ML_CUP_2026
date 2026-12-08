"""Within the deep consensus, compare a positive with same-category negatives equally far above and below it."""
import json
import numpy as np
import polars as pl
from .data import HERE,WORK,PREPARED,KEYS,source
from .train import ARMS
from ..choice_expert.evaluate import FIT_END,TUNE_END


def main():
    with np.load(WORK/'context.npz') as p:d={k:p[k] for k in p.files}
    roster=pl.read_parquet(WORK/'consensus.parquet')
    cat=source(PREPARED/'val'/'*.parquet',roster.select(KEYS),['category_id'])['category_id'].to_numpy()
    support=roster['support'].to_numpy();ranks=roster['release_rank'].to_numpy()
    with np.load(WORK/'outputs.npz') as p:pred={k:p[k] for k in ARMS}
    y=d['target'];t=d['ts'];answer={}
    for wave,valid in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        owners=[];pos=[];above=[];below=[];weights=[]
        for j in np.flatnonzero(valid[d['starts']]):
            lo=d['starts'][j];hi=lo+d['sizes'][j]
            ids=lo+np.argsort(ranks[lo:hi],kind='stable')
            for rp in np.flatnonzero(support[ids]&(y[ids]==1)):
                gaps=np.arange(1,min(10,rp,len(ids)-rp-1)+1)
                lhs=ids[rp-gaps];rhs=ids[rp+gaps];p=ids[rp]
                ok=support[lhs]&support[rhs]&(y[lhs]==0)&(y[rhs]==0)&(cat[lhs]==cat[p])&(cat[rhs]==cat[p])
                a=lhs[ok];b=rhs[ok]
                if not len(a):continue
                owners.extend([j]*len(a));pos.extend([p]*len(a));above.extend(a);below.extend(b);weights.extend([1/len(a)]*len(a))
        owners=np.array(owners);pos=np.array(pos);above=np.array(above);below=np.array(below)
        # Uniform feeds, then positives, then matched triplets around that positive.
        uu,counts=np.unique(owners,return_inverse=True)
        w=np.asarray(weights)/np.bincount(counts,weights=weights)[counts]/len(uu)
        def evaluate(values):
            victories=[]
            for neg in (above,below):
                diff=values[pos]-values[neg]
                victories.append((diff>0)+.5*(diff==0))
            rate=(victories[0]+victories[1])/2
            return {'accuracy':float(w@rate),'ties':float(w@((values[pos]==values[above]).astype(float)+(values[pos]==values[below]))/2)}
        measures={k:evaluate(v) for k,v in pred.items()}
        measures['base_rank']=evaluate(-ranks)
        assert abs(measures['base_rank']['accuracy']-.5)<1e-12
        answer[wave]={'matched_feeds':len(uu),'matched_positives':len(np.unique(pos)),'triplets':len(pos),'models':measures}
    (HERE/'matched.json').write_text(json.dumps(answer,indent=2)+'\n')
    print(answer,flush=True)


if __name__=='__main__':main()
