"""Measure the correctness of the chosen dose on genuine opposite outcomes, with the same pairs for all arms."""
import json
import numpy as np
from scipy.special import expit
from .data import HERE,WORK,ARCHIVE,write


def main():
    p=np.load(WORK/'pairs.npz');votes=np.load(WORK/'votes.npy');d=np.load(ARCHIVE)
    ref=json.loads((HERE/'official.json').read_text());a=ref['weights']['global_real']
    l,r,g=(p[k] for k in ('left','right','g'));base=d['b'][l].astype('f8')-d['b'][r];goal=d['y'][l];res={}
    for phase in ('fit','cal','early','late'):
        ok=d[phase][g]&(votes[:,2]>=8)&(goal!=d['y'][r]);t=goal[ok].astype('f8')
        row={}
        for label,correct in [('base',np.zeros(len(g))),('real',votes[:,0]),('sham',votes[:,1]),('stratum',votes[:,6])]:
            z=base[ok]+a*correct[ok];q=expit(z)
            hit=(z>0)==t;old=(base[ok]>0)==t
            row[label]=dict(pairs=len(z),wins=int(hit.sum()),ties=int((z==0).sum()),fixed=int((hit&~old).sum()),lost=int((~hit&old).sum()),
                            brier=np.mean((q-t)**2),logloss=np.mean(np.logaddexp(0,z)-t*z))
        res[phase]=row
    write('calibrated-pairs',dict(alpha=a,periods=res))
if __name__=='__main__':main()
