"""Compare history-only topic forecasts to the topic probabilities implied by the incumbent."""
import json
import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from .train import WORK,HERE
from ..organic_choices.evaluate import baselines
from ..choice_expert.evaluate import components,FIT_END,TUNE_END

def main():
    raw,fit,_,scores,_=baselines()
    rank=pl.read_parquet(WORK/"ranking.parquet").sort("feed_id","item_id")
    keys=["feed_id","item_id"]
    assert rank.select(keys).cast(raw.select(keys).schema).equals(raw.select(keys))
    f,y,t=[raw[k].to_numpy() for k in ["feed_id","target","timestamp"]]
    b=scores["choice_release"].astype(float)
    at,n=components(f[fit])
    v=b[fit]
    lab=y[fit]/np.repeat(np.add.reduceat(y[fit],at),n)
    def loss(scale):
        z=v*scale
        z-=np.repeat(np.maximum.reduceat(z,at),n)
        denom=np.add.reduceat(np.exp(z),at)
        return (np.log(denom).sum()-lab@z)/len(n)
    alpha=minimize_scalar(loss,bounds=(.1,6),method="bounded").x
    answer={"baseline_logit_multiplier_fit_on_7533":float(alpha),"waves":{}}
    for wave, select in [("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)]:
        p=rank.filter(pl.Series(select))
        node,covered,life=[p[k].to_numpy() for k in ["group_node","covered","prob_real"]]
        yy=y[select];vv=b[select]
        at,n=components(f[select]);observed=[];expected=[];share=[]
        comp=np.zeros(4,int)
        for a,size in zip(at,n):
            sl=slice(a,a+size)
            cover=covered[sl];label=yy[sl];prob=softmax(alpha*vv[sl])
            observed.append(label[cover].sum()/label.sum());expected.append(prob[cover].sum());share.append(cover.mean())
            active,inv=np.unique(node[sl][cover],return_inverse=True)
            if len(active)<2 or not label[cover].sum():continue
            probs=np.bincount(inv,weights=prob[cover])
            hist=np.zeros(len(active));hist[inv]=life[sl][cover]
            counts=np.bincount(inv,weights=label[cover])
            if np.sum(counts>0)!=1 or label[~cover].sum():continue
            winner=counts.argmax()
            pred_a=probs.argmax(); pred_b=hist.argmax()
            comp+=np.array([int(pred_a==winner and pred_b==winner),int(pred_a==winner and pred_b!=winner),
                            int(pred_a!=winner and pred_b==winner),int(pred_a!=winner and pred_b!=winner)])
        answer["waves"][wave]={"feeds":len(n),"equal_feed_mean_candidate_share":float(np.mean(share)),
                "equal_feed_mean_target_share":float(np.mean(observed)), "equal_feed_mean_estimated_mass":float(np.mean(expected)),
                "single_chosen_covered_topic_at_least_two_covered_topics":{"feeds":int(comp.sum()),
                    "both_right":int(comp[0]),"only_incumbent":int(comp[1]),"only_history_forecast":int(comp[2]),"neither_right":int(comp[3])}}
    (HERE/"mass.json").write_text(json.dumps(answer,indent=2)+"\n")
    print(answer)

if __name__=="__main__":
    main()
