"""Expose each pre-trained student to the same older randomized feeds, with independent blend calibration."""
import json
import numpy as np
import torch
from .prepare import HERE,WORK,FEATURES
from ...organic_choices.evaluate import baselines
from ...full_list_sampling.train import Scorer,predict
from ...choice_expert.evaluate import components


def main():
    d,fit,_,_,_=baselines()
    f,t,u,y=[d[k].to_numpy() for k in ('feed_id','timestamp','user_id','target')]
    st,n=components(f)
    cut=json.loads((HERE/'sources.json').read_text())['cutoff']
    calib=fit&(t>=cut);train=fit&(t<cut)&~np.isin(u,u[calib&(u>0)])
    feeds=np.flatnonzero(train[st])
    source=np.load(FEATURES/'val/x.npy',mmap_mode='r')
    x=torch.from_numpy(source.copy()).cuda().half()
    target=torch.from_numpy(y.astype('f4')).cuda()
    torch.set_num_threads(2)
    for seed in (42,666):
        for arm in ('ordinary','weighted','shuffled'):
            state=torch.load(WORK/f'{arm}-{seed}.pt',weights_only=True,map_location='cuda')
            model=Scorer(state['mean'],state['deviation']).cuda()
            model.load_state_dict(state)
            opt=torch.optim.AdamW([p for k,p in model.named_parameters() if k!='position.weight'],
                                  lr=.00015,weight_decay=.001,fused=True)
            begin=model.net[-1].weight.detach().clone()
            steps=0
            for epoch in range(3):
                order=np.random.default_rng(1903+seed+epoch).permutation(feeds)
                for k in range(0,len(order),64):
                    ids=order[k:k+64];slots=np.arange(n[ids].max())
                    ok=slots[None,:]<n[ids,None]
                    ix=(st[ids,None]+np.where(ok,slots[None,:],0)).astype('i8')
                    q=torch.from_numpy(ix).cuda(); valid=torch.from_numpy(ok).cuda()
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        logits=model(x[q])
                    logits=logits.masked_fill(~valid,-1e5).log_softmax(-1)
                    yy=target[q]*valid
                    loss=-(logits*yy).sum(1).div(yy.sum(1)).mean()
                    loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step();steps+=1
            assert torch.isfinite(loss) and not torch.equal(begin,model.net[-1].weight)
            torch.save(model.state_dict(),WORK/f'{arm}-{seed}-adapted.pt')
            predict(model,'val',WORK/f'{arm}-{seed}-adapted-val.npy',torch.device('cuda'))
            print(seed,arm,steps,flush=True)
    (HERE/'adaptation.json').write_text(json.dumps(dict(feeds=len(feeds),epochs=3,steps=steps,
              lr=.00015,blend_feeds=int(calib[st].sum()),no_shared_known_buyers=True),indent=2)+'\n')


if __name__=='__main__':main()
