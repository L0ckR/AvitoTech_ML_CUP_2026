"""Predict strictly later organic actions versus the original independently drawn hard negatives."""
import sys,json
import numpy as np
from .stage import HERE,WORK,SOURCE
sys.path.append('/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages')
import torch
from ..model import Sequence

@torch.inference_mode()
def main():
    torch.set_num_threads(2);e=np.load(WORK/'events.npy');fit=np.load(SOURCE/'organic-fit.npy')
    perm=np.load(WORK/'perm.npy');z=np.load(WORK/'states.npy').astype('f4');z/=np.linalg.norm(z,axis=1)[:,None]
    # Both conditions retain exactly the same number of strictly earlier witnesses per identity.
    keep=fit[e[:,0]]&fit[e[perm,0]]
    ids,counts=np.unique(e[keep,3],return_counts=True);st=np.r_[0,counts.cumsum()]
    bank=np.flatnonzero(keep)
    order=np.argsort(e[:,0]*32+e[:,1]);key=e[order,0]*32+e[order,1]
    times=np.load(SOURCE/'organic-timestamp.npy');assert times[fit].max()<times[~fit].min()
    tasks=np.load(SOURCE/'hold-tasks.npy');stable=np.load(SOURCE/'train-items.npy',mmap_mode='r')
    target=tasks[:,2];book=np.load(SOURCE/'train-codes.npy',mmap_mode='r')
    ix=np.searchsorted(key,tasks[:,0]*32+tasks[:,1]).clip(max=len(key)-1);have=key[ix]==tasks[:,0]*32+tasks[:,1]
    vec=np.load(SOURCE/'train-vectors.npy',mmap_mode='r')
    model=Sequence().eval();model.load_state_dict(torch.load(SOURCE/'organic-ordered.pt',map_location='cpu',weights_only=True))
    result={}
    for j,label in [(3,'same_fine_sid'),(4,'same_coarse_sid')]:
        neg=tasks[:,j];ia=np.searchsorted(ids,stable[target]).clip(max=len(ids)-1);ib=np.searchsorted(ids,stable[neg]).clip(max=len(ids)-1)
        rows=np.flatnonzero(have&(neg!=0)&(ids[ia]==stable[target])&(ids[ib]==stable[neg])&(stable[neg]!=stable[target]))
        # One decision per future buyer, independent of scores and outcomes within the available tasks.
        rows=rows[np.unique(tasks[rows,0],return_index=True)[1]]
        q=z[order[ix[rows]]]
        assert not np.any(fit[tasks[rows,0]])
        def direct(name):
            xx=name[rows]
            local=(torch.from_numpy(np.ascontiguousarray(vec[xx])),torch.from_numpy(np.ascontiguousarray(book[xx])))
            return np.einsum('ij,ij->i',q,model.target(torch.arange(len(rows)),local).numpy())
        margins={'direct_item':direct(target)-direct(neg)}
        for name,replace in [('actual_memory',False),('shuffled_memory',True)]:
            values=[]
            for a,b,qq in zip(ia[rows],ib[rows],q):
                pair=[]
                for k in (a,b):
                    sel=bank[st[k]:st[k+1]]
                    if replace:sel=perm[sel]
                    d=np.sort(z[sel]@qq)[::-1]
                    pair.append(d[:3].mean())
                values.append(pair[0]-pair[1])
            margins[name]=np.asarray(values)
        result[label]={'independent_future_buyers':len(rows),'later_actual_choices':len(rows),
                'scores':{k:float(np.mean((d>0)+.5*(d==0))) for k,d in margins.items()}}
    print(result,flush=True);(HERE/'older-choices.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
