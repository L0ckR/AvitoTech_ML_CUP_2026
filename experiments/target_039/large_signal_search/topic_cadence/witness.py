"""Replicate the label-free, split-item observed-order witness on earlier source impressions."""
import json
import numpy as np
from .data import HERE,WORK,MENU
from .model import choose_pairs,acc,CUTOFF

def main():
    keys=['row','topic','count','prob','positive','hcount','all_positive','all_prob','cross','cross_sham']
    with np.load(WORK/'train.npz') as file:d={k:file[k] for k in keys}
    ts=np.load(MENU/'train.npz')['ts'][d['row']];results={}
    for name,m in [('older',ts<CUTOFF),('held',ts>=CUTOFF)]:
        a,b=choose_pairs(d,m,True).T
        scores={}
        for label,z in [('real_clumps',d['cross'][:,0]),('fake_clumps',d['cross_sham'][:,0]),('real_alternation',d['cross'][:,1]),('fake_alternation',d['cross_sham'][:,1])]:
            delta=z[a]-z[b];scores[label]={'accuracy':acc(delta),'ties':int((delta==0).sum())}
        results[name]=dict(n=len(a),scores=scores)
    (HERE/'witness.json').write_text(json.dumps(results,indent=2)+'\n');print(results,flush=True)
if __name__=='__main__':main()
