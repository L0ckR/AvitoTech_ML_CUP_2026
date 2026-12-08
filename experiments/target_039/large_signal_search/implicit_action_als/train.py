import json
import sys
import time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4];sys.path.insert(0,str(ROOT))
sys.path.append('/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages')
import torch
from experiments.target_039.large_signal_search.implicit_action_als.data import HERE,WORK
RANK=24;ALPHA=16.;REG=10.
def gpu(x):return torch.from_numpy(np.ascontiguousarray(x)).to('cuda')
class Design:
    def __init__(self,off,ix):
        n=np.diff(off).astype('i4');self.n=n;self.off=gpu(off.astype('i4'));self.ix=gpu(ix)
        cell=np.ceil(np.log2(n.clip(1))).astype('i4')
        self.plan=[]
        for k in np.unique(cell[n>0]):
            use=np.flatnonzero((n>0)&(cell==k)).astype('i4');w=int(n[use].max())
            self.plan.append((gpu(use),gpu(n[use]),w))
    def solve(self,factors,gram=None):
        d=factors.shape[1]
        if gram is None:gram=factors.T@factors
        base=gram+REG*torch.eye(d,device='cuda')
        ans=torch.zeros((len(self.n),d),device='cuda')
        for idx,sizes,width in self.plan:
            ar=torch.arange(width,dtype=torch.int32,device='cuda');batch=min(8192,max(1,150000//width))
            for at in range(0,len(idx),batch):
                rows=idx[at:at+batch];ns=sizes[at:at+batch];valid=ar[None,:]<ns[:,None]
                loc=self.off[rows.long()][:,None]+torch.minimum(ar[None,:],ns[:,None]-1)
                vec=factors[self.ix[loc.long()].long()]*valid[:,:,None]
                G=vec.transpose(1,2)@vec*ALPHA+base
                rhs=(1+ALPHA)*vec.sum(1)
                chol,info=torch.linalg.cholesky_ex(G);x=torch.cholesky_solve(rhs.unsqueeze(2),chol).squeeze(-1)
                ans[rows.long()]=x
        assert torch.isfinite(ans).all()
        return ans
def obj(X,Y,u,i):
    s=float(((X.T@X)*(Y.T@Y)).double().sum())+REG*float(X.square().double().sum()+Y.square().double().sum())
    for at in range(0,len(u),500000):
        a=u[at:at+500000];b=i[at:at+500000]
        v=(X[a]*Y[b]).sum(1)
        s+=float(((1+ALPHA)*(1-v).square()-v.square()).double().sum())
    return s
def main():
    start=time.monotonic();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    z=np.load(WORK/'graph.npz');ur=z['uoff'];ir=z['ioff'];uv=z['uit'];U=Design(ur,uv);I=Design(ir,z['iuser'])
    row=gpu(np.repeat(np.arange(len(ur)-1,dtype='i4'),np.diff(ur)));col=U.ix
    random=np.random.default_rng(715321);Y=gpu(random.normal(0,.1,size=(len(ir)-1,RANK)).astype('f4'))
    losses=[]
    for ep in range(4):
        X=U.solve(Y);Y=I.solve(X);v=obj(X,Y,row,col);losses.append(v)
        print('implicit ALS',ep+1,'objective',v,'time',time.monotonic()-start,flush=True)
    assert np.all(np.diff(losses)<0)
    X=U.solve(Y)
    # CPU, float64, independent solution for a small set of nonempty users.
    test=np.flatnonzero(np.diff(ur)>0);test=test[np.linspace(0,len(test)-1,40,dtype=int)]
    gram=(Y.double().T@Y.double()).cpu().numpy()+REG*np.eye(RANK);fy=Y.cpu().numpy().astype('f8')
    err=[]
    for j in test:
        vv=fy[uv[ur[j]:ur[j+1]]];expected=np.linalg.solve(gram+ALPHA*vv.T@vv,(1+ALPHA)*vv.sum(0));err.append(float(np.max(abs(expected-X[j].cpu().numpy()))))
    assert max(err)<1.e-4
    base=Y.T@Y
    off=z['offsets'];docs=np.load(WORK/'docs.npy',mmap_mode='r')
    D=Design(off,docs.copy());all_vec=D.solve(X);ids=z['ids'];hd=z['head'];head=all_vec[gpu(hd).long()]
    np.save(WORK/'vectors.npy',all_vec.cpu().numpy())
    np.save(WORK/'gram.npy',(head.T@head).cpu().numpy())
    summary=dict(rank=RANK,alpha=ALPHA,lambda_ridge=REG,epochs=4,objective=losses,nonzero_vectors=int((all_vec.abs().amax(1)>0).sum()),
                 max_CPU_vs_GPU_absolute=max(err),cpu_audited_users=len(err),elapsed_seconds=time.monotonic()-start,
                 gpu_max_reserved_bytes=int(torch.cuda.max_memory_reserved()))
    (HERE/'training.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)
if __name__=='__main__':
    with torch.inference_mode():main()
