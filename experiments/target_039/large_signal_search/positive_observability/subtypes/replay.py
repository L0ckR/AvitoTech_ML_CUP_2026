"""Check published subtype logits independently against the archived linear coefficients."""
import json
import numpy as np
from scipy.special import expit
from . import data
from .anchor16 import run as looser
from .train import extra,measure
from ...input_information.sequence_negatives.choice_pilot.data import WORK as VK,NSTATIC

def main():
    X=np.load(VK/'val-X.npy',mmap_mode='r');vc=np.load(VK/'val-cat.npy')
    rows=np.sort(np.random.default_rng(710141).choice(len(X),4096,replace=False))
    out={}
    for name,work,src in [('strict',data.WORK,data.SOURCE),('anchor16',looser.WORK,looser.SOURCE)]:
        h=np.load(work/'hold.npz');p=np.load(work/'fit.npz');line={}
        info=json.loads(((data.HERE if name=='strict' else looser.HERE)/'training.json').read_text())
        for arm in ['real','sham','item']:
            state=np.load(work/f'{arm}.npz');w=state['w'];m=state['mean'];s=state['sd']
            def check(v,c):
                normalized=np.clip((v-m)/s,-6,6)
                if arm=='item':normalized[...,NSTATIC:]=0
                return np.einsum('...k,k->...',normalized,w[:len(m)])+w[len(m)+c.astype('i4')]
            hscore=check(h['X'],h['category']);vscore=check(X[rows],vc[rows])
            er1=np.max(abs(hscore-np.load(work/f'hold-{arm}.npy')))
            er2=np.max(abs(vscore-np.load(work/f'val-{arm}.npy',mmap_mode='r')[rows]))
            assert max(er1,er2)<2e-6
            nuisance=np.array(info['arms'][arm]['screen_nuisance'])
            line[arm]={'hold_max_error':float(er1),'official_rows':len(rows),'official_max_error':float(er2),
                       'screen_only':measure(extra(h)@nuisance,h)['all']}
        def reasons(archive):
            cnt=0
            for part in np.unique(archive['shard']):
                sh=data.Shard('train',int(part));flags=np.load(src/f'{part:03d}/reason.npy',mmap_mode='r')
                rr=np.flatnonzero(archive['shard']==part);slots=sh.offset[archive['local'][rr],None]+archive['slots'][rr]
                cnt+=int((flags[slots]!=0).sum())
            return cnt
        line['sampled_reason_flags']={k:reasons(db) for k,db in [('fit',p),('hold',h)]}
        out[name]=line
    data.write('replay',out)
    print(out,flush=True)


if __name__=='__main__':main()
