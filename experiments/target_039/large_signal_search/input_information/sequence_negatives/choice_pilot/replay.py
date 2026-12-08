"""Replace only the buyer on the same recorded held menu, retaining each original candidate."""
from functools import lru_cache
import numpy as np
import torch
from .data import WORK,Shard,vectors,get_features,hash64,write,NSTATIC
from .train import Model,predict,eval_choice


def main():
    torch.set_num_threads(2)
    fit=dict(np.load(WORK/'fit.npz'));hold=dict(np.load(WORK/'hold.npz'))
    bank=vectors('train')
    @lru_cache(maxsize=24)
    def part(p):return Shard('train',int(p))
    def cells(d):
        h=np.rint(d['X'][:,0,-1]*128).astype('i4')
        return np.c_[d['cat'],np.floor(np.log2(d['size'])).astype('i4'),np.floor(np.log2(h+1)).astype('i4')]
    a,b=cells(fit),cells(hold)
    pools={tuple(k):np.flatnonzero(np.all(a==k,axis=1)) for k in np.unique(a,axis=0)}
    bycat={k:[c for c in pools if c[0]==k] for k in np.unique(b[:,0])}
    rng=hash64(hold['uid'].astype('u8')+1023189)
    altered=np.empty_like(hold['X']);strict=0;ncheck=0;used=[]
    for j,row in enumerate(b):
        available=bycat[row[0]]
        assert len(available)>0
        cell=tuple(row)
        if cell in pools:strict+=1
        else:cell=min(available,key=lambda c:(abs(c[1]-row[1])+abs(c[2]-row[2]),c))
        where=pools[cell];k=where[int(rng[j])%len(where)]
        assert fit['new_t'][k]<hold['old_t'][j] and fit['uid'][k]!=hold['uid'][j]
        used.append(k)
        sh=part(hold['shard'][j]);g=hold['local'][j];raw=sh.iid[sh.offset[g]:sh.offset[g+1]]
        loc=np.array([np.flatnonzero(raw==item)[0] for item in hold['items'][j]])
        alt=(part(fit['shard'][k]),fit['local'][k])
        altered[j]=get_features(sh,g,loc,bank,alt)[0]
        if j%53==0:
            actual=get_features(sh,g,loc,bank)[0]
            np.testing.assert_array_equal(actual,hold['X'][j])
            ncheck+=1
    np.testing.assert_array_equal(altered[...,:NSTATIC],hold['X'][...,:NSTATIC])
    cp=torch.load(WORK/'real.pt',map_location='cpu',weights_only=True);m=Model()
    m.load_state_dict(cp['state']);m.eval()
    mean,sd=map(lambda a:np.array(a,'f4'),[cp['mean'],cp['sd']])
    cat=np.repeat(hold['cat'][:,None],4,axis=1);true=np.load(WORK/'hold-real.npy')
    alt=predict(m,altered,cat,False,mean,sd)
    ctrl=eval_choice(alt,hold,None)
    single=predict(m,hold['X'].reshape(-1,hold['X'].shape[-1]),cat.ravel(),False,mean,sd).reshape(-1,4)
    error=np.max(abs(single-true));assert error<2.e-6
    a=true[:,0,None]-true[:,1:];b=alt[:,0,None]-alt[:,1:]
    out={'original_recomputed_cases':ncheck,'individual_vs_quad_max_error':float(error),
         'cases':len(hold['uid']),'cases_matched_category_size_history_bin':strict,
         'distinct_donors':len(np.unique(used)), 'real_only_correct_pairs':int(((a>0)&(b<=0)).sum()),
         'swapped_only_correct_pairs':int(((b>0)&(a<=0)).sum()),'same_network_different_buyer':ctrl}
    write('replay',out);print(out,flush=True)


if __name__=='__main__':main()
