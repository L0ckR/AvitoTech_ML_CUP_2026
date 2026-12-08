import argparse
import json
import time

import numpy as np
import torch

from neural_model import HistoryRanker,ranking_loss
from ..r02_tuning.run import FULL,schedule,write
from .model import GraphRanker
from .data import val,batch,cache,digest,ANCHOR,HERE,WORK,FIT_END

SEEDS=(42,666)
ARMS=('zero','real','shuffled')
MICRO=16

@torch.inference_mode()
def predict(z,model,ids,arm,device):
    model.eval();d=z['data']
    size=np.diff(d.offsets);h=np.diff(d.history_offsets)
    pool=ids[np.lexsort((size[ids],h[ids]//32,size[ids]//32))]
    out=np.full(len(d.keys),np.nan,'f4')
    for start in range(0,len(pool),32):
        ix=pool[start:start+32];b=batch(z,ix,arm,device)
        s=model(b)[~b['candidate_padding']].float().cpu().numpy()
        rows=np.concatenate([np.arange(d.offsets[i],d.offsets[i+1]) for i in ix])
        out[rows]=s
    return out[z['src']]

@torch.inference_mode()
def parity(z,state,seed,device):
    d=z['data'];pool=z['final_hold'];outer=z['tt']>FIT_END
    n=np.diff(d.offsets)[pool];sort=pool[np.argsort(n,kind='stable')]
    ids=sort[np.linspace(0,len(sort)-1,27,dtype=int)]
    native=HistoryRanker(**state['model_params']).to(device)
    native.load_state_dict(state['state_dict'],strict=True);native.eval()
    graph=GraphRanker(state).to(device).eval()
    a=predict(z,native,ids,'zero',device);mask=np.isfinite(a)
    live={}
    for arm in ARMS:
        got=predict(z,graph,ids,arm,device)
        np.testing.assert_array_equal(a[mask],got[mask]);live[arm]=float(np.max(np.abs(a[mask]-got[mask])))
    past=cache(z,seed)[z['src']][mask]
    err=np.abs(a[mask]-past)
    if device=='cpu':
        assert err.max()<2e-5,(seed,err.max())
    else:
        # Batched CUDA attention and the stored CPU logits use different kernels.
        # The within-device architecture parity above remains exact.
        assert err.max()<.003 and err.mean()<.0003,(seed,err.max(),err.mean())
    return dict(seed=seed,native_rows=int(mask.sum()),length_range=[int(n.min()),int(n.max())],
                native_to_new=live,archive_raw_max=float(err.max()),archive_raw_mean=float(err.mean()))

def train(z,state,seed,arm,plan,embedding_lr=None,prefix=""):
    model=GraphRanker(state).cuda().train()
    if embedding_lr is None:
        params=model.parameters()
    else:
        native=[v for k,v in model.named_parameters() if k!='group_embedding.weight']
        params=[{'params':native},{'params':list(model.group_embedding.parameters()),'lr':embedding_lr}]
    opt=torch.optim.AdamW(params,lr=1.e-4,weight_decay=.01)
    t0=time.monotonic()
    for step,indices in enumerate(plan):
        opt.zero_grad(set_to_none=True)
        for at in range(0,len(indices),MICRO):
            # Matches the archive-check runner's control, including its microbatch dropout sequence.
            torch.manual_seed(seed*10_000_000+step*4+at//MICRO)
            use=indices[at:at+MICRO]
            b=batch(z,use,arm,'cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):
                s=model(b)
                loss=ranking_loss(s,b['target'],b['candidate_padding'],kind='listnet')
            (loss*(len(use)/len(indices))).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (step+1)%120==0:print(seed,arm,step+1,round(time.monotonic()-t0,1),flush=True)
    w={k:v.detach().cpu() for k,v in model.state_dict().items()}
    delta=list(k for k,v in state['state_dict'].items() if not torch.equal(w[k],v))
    assert len(delta)==len(state['state_dict'])==46
    learned=w['group_embedding.weight'].norm(dim=1).numpy()
    assert learned[0]==0 and (np.count_nonzero(learned)==(0 if arm=='zero' else 3))
    path=WORK/f'{prefix}seed-{seed}-{arm}.pt'
    torch.save(w,path.with_suffix('.tmp'));path.with_suffix('.tmp').replace(path)
    ids=z['data'].feeds['feed_id'].to_numpy()[plan.ravel()]
    return model,dict(steps=len(plan),visits=len(ids),unique=len(np.unique(ids)),order_sha256=digest(ids.astype('<i8').tobytes()),
                      changed_native_tensors=len(delta),native_parameters=sum(v.numel() for v in state['state_dict'].values()),
                      graph_norm=learned.tolist(),seconds=time.monotonic()-t0)

def main():
    cli=argparse.ArgumentParser();cli.add_argument('mode',choices=['parity','gpu','evaluate','test','gain','test-gain','test-gain-replace','half','half-score']);args=cli.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if args.mode.startswith('half'):
        from .half import main as half
        half(score_only=args.mode=='half-score');return
    if args.mode=='gain':
        from .gain import main as gain
        gain();return
    if args.mode.startswith('test'):
        from .release import main as release
        release('gain-' if 'gain' in args.mode else '', 'replace' if args.mode.endswith('replace') else 'pure');return
    if args.mode=='gpu':assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0]>=8
    z=val()
    if args.mode=='evaluate':
        from .evaluate import evaluate
        evaluate(z);return
    for seed in SEEDS:
        file=ANCHOR.parent.parent/f'seed-{seed}/pretrained.pt'
        p=torch.load(file,map_location='cpu',weights_only=True)
        assert z['p']['normalization']==p['normalization'] and z['p']['model_params']==p['model_params']
        device='cpu' if args.mode=='parity' else 'cuda'
        rc=parity(z,p,seed,device);rc['sha256']=digest(file.read_bytes())
        write(HERE/f'parity-{device}-{seed}.json',rc)
        print('parity',device,rc,flush=True)
        if args.mode=='parity':continue
        plan=schedule(z['data'],z['final_train'],FULL,seed=seed)
        assert len(np.unique(plan))==7533 and plan.shape==(472,32)
        for arm in ARMS:
            score=WORK/f'pred-{seed}-{arm}.npy';receipt=HERE/f'train-{seed}-{arm}.json'
            if receipt.exists() and score.exists() and (WORK/f'seed-{seed}-{arm}.pt').exists():continue
            model,audit=train(z,p,seed,arm,plan)
            s=predict(z,model,z['final_hold'],arm,'cuda')
            assert np.array_equal(np.isfinite(s),z['tt']>FIT_END)
            np.save(score,s)
            if arm=='real':
                no_flags=predict(z,model,z['final_hold'],'zero','cuda')
                np.save(WORK/f'pred-{seed}-real-flags-removed.npy',no_flags)
            audit.update(device=torch.cuda.get_device_name(0),seed=seed,arm=arm,production_sha256=rc['sha256'])
            if seed==666 and arm=='zero':
                reference=np.load('/tmp/avito-end-to-end-tuning-study/gpu/fixedcpu-0.npy')
                mask=np.isfinite(s)
                err=np.abs(reference[mask]-s[mask])
                audit['repeated_gpu_zero_max']=float(err.max())
                audit['repeated_gpu_zero_mean']=float(err.mean())
            write(receipt,audit); print('trained',seed,arm,audit,flush=True)
    if args.mode=='gpu':
        from .evaluate import evaluate
        evaluate(z)
if __name__=='__main__':main()
