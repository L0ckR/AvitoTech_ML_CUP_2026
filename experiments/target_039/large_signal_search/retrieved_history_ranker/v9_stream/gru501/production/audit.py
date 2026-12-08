"""Compare sliced gradients to a per-feed implementation, including empty and all-random targets."""
import numpy as np
import torch

from . import worker as w


def main():
    torch.set_num_threads(1)
    source = w.learn.sources()[0]
    rng = torch.Generator().manual_seed(501)
    sizes = torch.tensor([1,4,2,8,7,3])
    mask = torch.arange(8)[None,:] < sizes[:,None]
    y = (torch.rand(mask.shape, generator=rng) > .67).float() * mask
    y[0] = 0
    pos = torch.argsort(torch.rand(mask.shape, generator=rng), dim=1)
    dom = torch.tensor([[1.,0.,0.],[1.,0.,0.],[0.,1.,0.],[.3,.7,0.],[.8,.2,0.],[.1,.9,0.]])
    score = torch.randn(mask.shape, generator=rng, requires_grad=True)
    aux = torch.randn(mask.shape, generator=rng, requires_grad=True)
    cs = sum(-(score[i,m].log_softmax(0)*y[i,m]).sum()/y[i,m].sum().clamp_min(1)
             for i,m in enumerate(mask))/512
    ps = sum(-(aux[i,m].log_softmax(0)*(-pos[i,m].float()/10.).softmax(0)).sum()*dom[i,0]
             for i,m in enumerate(mask))/dom[:,0].sum()
    direct = torch.autograd.grad(cs+.5*ps,(score,aux))
    main_ce = 0
    position_ce = 0
    for idx in ([0,1,2],[3],[4,5]):
        b = dict(cmask=mask[idx], y=y[idx], pos=pos[idx], dom=dom[idx])
        a,p = w.losses(score[idx],aux[idx],b,dom[:,0].sum(),source)
        main_ce += a
        position_ce += p
    computed = torch.autograd.grad(main_ce+.5*position_ce,(score,aux))
    if any(g[~mask].abs().sum() for g in computed):
        raise ValueError('Nonzero gradient on padding')
    for a,b in zip((*direct,cs,ps),(*computed,main_ce,position_ce),strict=True):
        torch.testing.assert_close(a,b,atol=2e-7,rtol=1e-5)
    plan,_,steps,feeds,rows,_ = w.specification()
    r=dict(logical_loss_value=[float(main_ce.detach()),float(position_ce.detach())],
           independent_max_gradient_error=[float((a-b).abs().max()) for a,b in zip(direct,computed,strict=True)],
           padded_gradient_exact_zero=True, feeds=int(np.sum(feeds)), candidates=int(np.sum(rows)),
           updates=int(np.sum(steps)), first128_updates=int(np.sum(steps[:16])),first128_feeds=int(np.sum(feeds[:16])),
           first128_candidates=int(np.sum(rows[:16])),recipe=plan)
    w.ev.write_report(w.HERE/'objective.json',r)
    print({k:v for k,v in r.items() if k!='recipe'})


if __name__=='__main__':
    main()
