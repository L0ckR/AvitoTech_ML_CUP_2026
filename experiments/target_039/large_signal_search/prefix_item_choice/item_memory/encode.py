import sys,json,time
sys.path.append('/tmp/avito-gate-temporal-venv/lib/python3.12/site-packages')
import torch
import numpy as np
from .stage import WORK,HERE,SOURCE
from ..model import Sequence
@torch.inference_mode()
def main():
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.045,0)
    model=Sequence().cuda().eval()
    model.load_state_dict(torch.load(SOURCE/'organic-ordered.pt',map_location='cpu',weights_only=True))
    h={k:np.load(SOURCE/f'organic-{k}.npy',mmap_mode='r') for k in ['history','cat','type','source']}
    v=np.load(SOURCE/'train-vectors.npy',mmap_mode='r');sid=np.load(SOURCE/'train-codes.npy',mmap_mode='r')
    e=np.load(WORK/'events.npy',mmap_mode='r');order=np.argsort(e[:,0],kind='stable')
    z=np.lib.format.open_memmap(WORK/'states.npy',mode='w+',dtype='f2',shape=(len(e),64))
    def forward(rows):
        who=e[rows,0];cut=e[rows,1];tokens=h['history'][who]
        ids=np.unique(np.append(tokens.ravel(),0));compact=np.searchsorted(ids,tokens).astype('i4')
        bank=tuple(torch.from_numpy(np.ascontiguousarray(b[ids])).cuda() for b in (v,sid))
        hist={k:torch.from_numpy(np.ascontiguousarray(vals[who])).cuda() for k,vals in h.items() if k!='history'}
        hist['history']=torch.from_numpy(compact).cuda()
        own=torch.arange(len(rows),device='cuda');cuts=torch.as_tensor(cut.copy(),device='cuda')
        q=model.state(own,cuts,hist,bank,False)
        return q.cpu().numpy(),hist,bank,own,cuts
    tm=time.monotonic()
    for j in range(0,len(e),640):
        rows=order[j:j+640];q,*_=forward(rows);z[rows]=q.astype('f2')
        if j%(640*240)==0:print('states',j,len(e),flush=True)
    z.flush();rows=np.random.default_rng(989).choice(len(e),128,replace=False);q,hist,bank,own,cuts=forward(rows)
    nn=np.linalg.norm(z[rows].astype(float),axis=1)
    np.testing.assert_allclose(nn,1.,rtol=0,atol=.0002)
    # Reshuffle both the destination and all post-destination metadata: none may affect a pre-action state.
    masked=torch.arange(hist['history'].shape[1],device='cuda')[None,:]<=cuts[:,None]
    for k,value in hist.items():
        choices=value.flip(0)
        hist[k]=torch.where(masked,choices,value)
    replay=model.state(own,cuts,hist,bank,False).cpu().numpy();np.testing.assert_array_equal(q,replay)
    audit=dict(rows=len(e),seconds=time.monotonic()-tm,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
        state_float16_sample_error=float(abs(z[rows].astype(float)-q).max()),past_mask_max_error=float(abs(q-replay).max()))
    print(audit,flush=True);(HERE/'state-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
if __name__=='__main__':main()
