"""Hindsight headroom available among rankings from the fixed scale grid and controls."""
import json
import numpy as np
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,components
from .evaluate import GRID
from .fit import ARMS,HERE,WORK,report


def run():
    d,b,_,_=make_baseline();f,i,y,t=(d[k] for k in ('f','i','y','t'))
    with np.load(WORK/'val.npz') as z:sc=z['values'].astype('f8')
    st,n=components(f);sc-=np.repeat(np.add.reduceat(sc,st,axis=0)/n[:,None],n,axis=0)
    scale=json.loads((HERE/'target.json').read_text())['rms'];sc/=scale
    out={}
    for name,mask in [('early',(t>FIT_END)&(t<=TUNE_END)),('late',t>TUNE_END)]:
        ref=assess(b[mask],f[mask],i[mask],y[mask])['ndcg'];res={}
        for j,k in enumerate(ARMS):
            trial=[]
            for a in GRID[1:]:
                score=(b[mask].astype('f8')+a*sc[mask,j]).astype('f4')
                trial.append(assess(score,f[mask],i[mask],y[mask])['ndcg']-ref)
            trial=np.asarray(trial);best=trial.max(0).clip(min=0)
            res[k]=dict(best_single_global_delta=float(max(0,trial.mean(1).max())),oracle_feed_delta=float(best.mean()),
                        feeds_could_help=int((best>1e-12).sum()))
        out[name]=res
    report('headroom.json',dict(description='Outcome-informed maximum over the nine prespecified rankings on each feed. Includes the incumbent. This is not deployable.',waves=out))


if __name__=='__main__':run()
