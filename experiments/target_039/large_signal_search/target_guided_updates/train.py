"""Learn a residual to the incumbent with source examples selected by target gradients."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.stats import spearmanr
from torch.func import functional_call, jvp
from torch.nn import functional as F

from ..choice_expert.evaluate import components, calibration
from ..cross_category_audience.evaluate import combine
from ..exact_covisits.recent.evaluate import arrays
from ..full_list_sampling.train import Scorer, WORK as PAIRS, weights_for
from ..organic_choices.evaluate import baselines, CHOICE
from ..paired_response_transfer.audit.check import CACHE as PRIOR
from ..prefix_item_choice.data import SUP

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-target-guided-updates')
PRETRAIN = Path('/tmp/avito-all-shards-transport')
ARMS = ('real', 'shuffled', 'uniform', 'target_only')


def device(values):
    return torch.from_numpy(np.asarray(values)).cuda()


def protected_target(separate_calibration=False):
    raw, fit, anchor, _, _ = baselines()
    f, i, u, t, y = [raw[k].to_numpy() for k in ('feed_id', 'item_id', 'user_id', 'timestamp', 'target')]
    st, size = components(f)
    with np.load(PRIOR/'prep.npz') as z:
        assert np.array_equal(z['f'], f) and np.array_equal(z['i'], i) and np.array_equal(y, z['y'])
        prior, base = z['prior'], z['b'].copy()
    donors = fit & (t < t[prior].min()) & ~np.isin(u, u[prior & (u>0)])
    assert donors[st].sum() == 5006 and prior[st].sum() == 2524
    keys, old, new = arrays('val')
    personal = pl.read_parquet(CHOICE/'validation-predictions-equal-42-666.parquet').sort('feed_id','item_id')
    for other in (keys, personal.select('feed_id','item_id')):
        assert other.cast(raw.select('feed_id','item_id').schema).equals(raw.select('feed_id','item_id'))
    diff = personal['direct'].to_numpy() - personal['intrinsic'].to_numpy()
    person = np.where(u>0, u, f).astype('uint64')
    fold = ((person*11400714819323198485) >> 63).astype(bool)
    fold_sizes = []
    groups = (donors & ~fold, donors & fold) if separate_calibration else (donors,)
    inner = ((person*15111065706836454659) >> 63).astype(bool) if separate_calibration else fold
    for group in groups:
        for held in (False, True):
            learn = group & (inner != held)
            apply = group & (inner == held)
            assert not np.intersect1d(u[learn & (u>0)],u[apply & (u>0)]).size
            pred, _ = calibration(anchor, diff, y, f, learn, st, size)
            pred, _ = combine(pred.astype(float), [old, new], y, learn, f)
            base[apply] = pred[apply]
            fold_sizes.append(int(apply[st].sum()))
    for k,a in [('feed',f[st]),('item',i),('target',y),('size',size)]:
        np.testing.assert_array_equal(a, np.load(SUP/'val'/f'{k}.npy'))
    return dict(x=device(np.load(SUP/'val/base.npy')), y=device(y.astype('f4')), base=device(base), st=st, size=size,
                use=np.flatnonzero(donors[st]), folds=fold_sizes, uid=u[st], time=t[st])


def source_data(target):
    p=SUP/'source'
    f, size, t, u = [np.load(p/(k+'.npy')) for k in ('feed','size','timestamp','uid')]
    assert not np.intersect1d(u, target['uid'][target['uid']>0]).size and t.max()<target['time'].min()
    use=np.flatnonzero(t<=np.quantile(t,.9,method='lower'))
    assert len(use)==439815
    st=np.r_[0,size.cumsum()[:-1]]
    assert np.array_equal(np.load(p/'target.npy').nonzero()[0],st)
    ix=st[:,None]+np.arange(8)
    ix=np.where(np.arange(8)<size[:,None],ix,-1).astype('i4')
    pair_feeds=[]; neg=[]
    for split in ('old','added'):
        with np.load(PAIRS/(split+'.npz')) as z:
            pair_feeds.append(z['feed']); neg.append(z['neg'])
    fs=np.concatenate(pair_feeds); order=np.argsort(fs); at=order[np.searchsorted(fs[order],f)]
    assert np.array_equal(f,fs[at]); count=np.concatenate(neg)[at]
    assert np.array_equal(size,1+np.minimum(count,7))
    pc=np.load(p/'pos.npy').astype('i2')
    strata=np.digitize(count,[20,50,119])*5 + np.digitize((pc[st]//12)%14,[2,5,8,11])
    return dict(x=device(np.load(p/'base.npy')), pc=device(pc), ix=device(ix), neg=device(count.astype('f4')),
                strata=strata, use=use)


def clean_rows(ids,target):
    size=target['size'][ids]; slot=np.arange(size.max());valid=slot<size[:,None]
    return device((target['st'][ids,None]+np.where(valid,slot,0)).astype('i8')),device(valid)


def clean_loss(net, ix, ok, target, frozen):
    logits=target['base'][ix]+net(target['x'][ix])-frozen[ix]
    positive=ok*target['y'][ix]
    return -(logits.masked_fill(~ok,-1e4).log_softmax(-1)*positive).sum(1).div(positive.sum(1)).mean()


@torch.no_grad()
def score(net,x):
    return torch.cat([net(part) for part in torch.split(x,8192)])


def normalize(dot):
    positive=dot.clamp_min(0)
    if positive.max().item()==0:
        return torch.ones_like(dot)
    normalized=(positive/positive.mean()).clamp_max(8)
    return normalized/normalized.mean()


def dot_losses(net,params,grads,x,margin,weights):
    # Directional derivative of every individual logistic risk through the entire learned scorer.
    direction={name:g.detach() for name,g in zip(params,grads)}
    with torch.no_grad():
        _, tangent=jvp(lambda theta:functional_call(net,theta,(x,)),(params,),(direction,))
        return ((tangent[:,1:]-tangent[:,:1])*margin.detach().sigmoid()*weights).sum(1)


def permuted(weights,groups,rng):
    idx=np.arange(len(groups))
    for g in np.unique(groups):
        active=groups==g
        idx[active]=rng.permutation(idx[active])
    return weights[idx]


def train(seed, target, source):
    path=PRETRAIN/f'ordinary-{seed}.pt'
    init=torch.load(path,weights_only=True,map_location='cuda');net=Scorer(init['mean'],init['deviation']).cuda()
    net.load_state_dict(init);net.position.requires_grad_(False)
    params={k:p for k,p in net.named_parameters() if p.requires_grad}
    frozen=score(net,target['x'])
    old=np.load(PRETRAIN/f'ordinary-{seed}-val.npy')
    # Official archived predictions use the same scorer and full precision input conversion.
    max_error=float(abs(frozen.cpu().numpy()-old).max())
    assert max_error<.025
    rng=np.random.default_rng(72033+seed)
    batches=[a for _ in range(3) for a in np.array_split(rng.permutation(target['use']),79)]
    cases=np.array_split(rng.permutation(source['use']),len(batches))
    shape=[len(b) for b in cases]; order_hash=hashlib.sha256(np.concatenate(cases).tobytes()).hexdigest()
    weight_batches=[];report={}
    for arm in ARMS:
        net.load_state_dict(init)
        opt=torch.optim.AdamW(params.values(),lr=.00013,weight_decay=.001,fused=True)
        shuffle_rng=np.random.default_rng(4909+seed)
        audit=[]; effective=[]; aligned=[]
        for step,(ids,prod) in enumerate(zip(batches,cases)):
            opt.zero_grad(set_to_none=True)
            rows,mask=clean_rows(ids,target)
            loss=clean_loss(net,rows,mask,target,frozen)
            if arm!='target_only':
                q=device(prod); src=source['ix'][q].long(); x=source['x'][src.clamp_min(0)]
                w=weights_for(source['neg'][q],src[:,1:]>=0,'importance')
                logits=net(x)+net.position(source['pc'][src.clamp_min(0)].long()).squeeze(-1)
                margin=logits[:,1:]-logits[:,:1]
                source_loss=(F.softplus(margin)*w).sum(1)
                if arm=='real':
                    grad=torch.autograd.grad(loss,tuple(params.values()),retain_graph=True)
                    dot=dot_losses(net,params,grad,x,margin,w)
                    if step in (0,118,236):
                        errors=[]
                        for k in [0,1,4,7]:
                            single=torch.autograd.grad(source_loss[k],tuple(params.values()),retain_graph=True)
                            exact=sum((a*b).sum() for a,b in zip(single,grad)).item()
                            errors.append(abs(exact-dot[k].item()))
                        assert max(errors)<3e-4
                        audit.append(max(errors))
                    case_weight=normalize(dot)
                    weight_batches.append(case_weight.cpu().numpy())
                    effective.append(float(case_weight.square().mean().reciprocal()))
                    if step%24==0:
                        control_ids=np.setdiff1d(target['use'],ids)
                        pick=np.random.default_rng(seed+step).choice(control_ids,96,replace=False)
                        rr,v=clean_rows(pick,target); other=clean_loss(net,rr,v,target,frozen)
                        separate=torch.autograd.grad(other,tuple(params.values()))
                        independent=dot_losses(net,params,separate,x,margin,w)
                        aligned.append([float(spearmanr(dot.cpu().numpy(),independent.cpu().numpy()).statistic),
                                        float((independent*(case_weight-1)).mean()),float(dot.mean())])
                elif arm=='shuffled':
                    case_weight=device(permuted(weight_batches[step],source['strata'][prod],shuffle_rng))
                else:
                    case_weight=torch.ones_like(source_loss)
                loss=loss+.5*(case_weight*source_loss).mean()
            loss.backward();torch.nn.utils.clip_grad_norm_(params.values(),2)
            opt.param_groups[0]['lr']=.00013*(.2+.8*(1+np.cos(np.pi*step/len(batches)))/2)
            opt.step()
        delta=(score(net,target['x'])-frozen).cpu().numpy()
        assert np.isfinite(delta).all() and delta.std()>.001
        np.save(WORK/f'{arm}-{seed}-val.npy',delta)
        torch.save(net.state_dict(),WORK/f'{arm}-{seed}.pt')
        report[arm]=dict(steps=len(batches),sources=0 if arm=='target_only' else sum(shape),source_order=order_hash,
                         meta_folds=target['folds'],max_initial_logit_error=max_error,mean_effective_fraction=np.mean(effective).item() if effective else None,
                         max_gradient_check=audit,independent_gradients=aligned,delta_std=float(delta.std()))
        (HERE/f'training-{seed}.json').write_text(json.dumps(report,indent=2)+'\n')
        print(seed,arm, len(batches),float(delta.std()),flush=True)


def main(seeds):
    torch.set_num_threads(2);WORK.mkdir(exist_ok=True)
    target=protected_target();source=source_data(target)
    for seed in seeds:train(seed,target,source)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seeds',nargs='+',type=int);main(p.parse_args().seeds)
