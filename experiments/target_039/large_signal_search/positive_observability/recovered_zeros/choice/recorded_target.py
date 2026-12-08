"""Additional source transfer: compare both zero-labeled competitors with a real positive from that menu."""
import numpy as np
import torch
from .data import WORK,TAGS,Shard,vectors,get_features,hash64,write
from .run import score


def main():
    torch.set_num_threads(2)
    bank=vectors('train');out={}
    for tag in TAGS:
        h=np.load(WORK/tag/'hold.npz')
        X,C,cases=[],[],[]
        for part in np.unique(h['shard']):
            sh=Shard('train',int(part))
            for k in np.flatnonzero(h['shard']==part):
                j=h['local'][k];sl=slice(sh.offset[j],sh.offset[j+1]);loc=h['slots'][k]
                cat=sh.cat[sl];idx=sh.iid[sl];pos=sh.pos[sl].astype('i4')
                unique,inv,count=np.unique(idx,return_inverse=True,return_counts=True)
                candidates=np.flatnonzero((sh.target[sl]==1)&(cat==cat[loc[0]])&(count[inv]==1)&(idx>0)&
                         (abs(pos-pos[loc[0]])<=10)&(abs(pos-pos[loc[1]])<=10))
                if not len(candidates):continue
                erase=abs(2*pos[candidates]-pos[loc].sum())
                p=candidates[np.lexsort((hash64(idx[candidates].astype('u8')+120309),erase))[0]]
                cols=np.r_[loc,p];x,_,c=get_features(sh,j,cols,bank)
                assert np.array_equal(sh.target[sl][cols],[0,0,1])
                X.append(x);C.append(c);cases.append(k)
        x,c=np.stack(X),np.stack(C);results={}
        for arm in ('real','sham','item'):
            s=score(WORK/tag,arm,x,c)
            def acc(a,b):
                z=s[:,a]-s[:,b];return dict(accuracy=float(((z>0)+.5*(z==0)).mean()),wins=int((z>0).sum()),count=len(z))
            results[arm]=dict(original_positive_vs_unobserved_zero=acc(2,1),original_positive_vs_future_seen_zero=acc(2,0),
                              future_seen_vs_unobserved_zero=acc(0,1))
        out[tag]={'eligible_late_buyers':len(h['uid']),'one_matched_original_positive':len(cases),'arms':results}
    write('recorded-target',out);print(out,flush=True)


if __name__=='__main__':main()
