"""Independent CPU audit of exact-swap NDCG weights, gradients, batches and target partitions."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import expit

from .. import train as base
from ..evaluate import FIT_END, TUNE_END, PRIOR, sup
from . import train


HERE = Path(__file__).resolve().parent


def reference(scores, labels, enumerate_swaps=True):
    """Independent ranking and positive/negative swaps. Scores are frozen for all swaps."""
    scores = np.asarray(scores, dtype='f8')
    labels = np.asarray(labels, dtype=int)
    order = np.lexsort((labels, -scores))
    ranked = labels[order].copy()
    pos = np.flatnonzero(ranked)
    neg = np.flatnonzero(ranked == 0)
    discount = 1 / np.log2(2. + np.arange(len(ranked)))
    ideal = np.sum(discount[:len(pos)])
    risk, grad = 0., np.zeros(len(labels))
    weights, margins, pairs = [], [], []
    if not len(pos) or not len(neg):
        return risk, grad, np.empty(0), np.empty((0,2),int)
    before = ranked @ discount / ideal
    for i in pos:
        if enumerate_swaps:
            swap = []
            for j in neg:
                after = ranked.copy()
                after[j], after[i] = after[i], after[j]
                swap.append(abs(after @ discount / ideal - before))
            w = np.array(swap) / len(neg)
        else:
            w = np.abs(discount[i] - discount[neg]) / (ideal * len(neg))
        margins = scores[order[neg]] - scores[order[i]]
        risk += np.dot(w, np.logaddexp(0., margins))
        dg = w * expit(margins)
        grad[order[i]] -= dg.sum()
        grad[order[neg]] += dg
        if enumerate_swaps:
            weights.extend(w)
            pairs.extend(zip(np.full(len(neg), order[i]), order[neg]))
    return float(risk), grad, np.asarray(weights), np.asarray(pairs,int).reshape(-1,2)


def tensor_check(feeds):
    lens = np.array([len(s) for s,_ in feeds])
    st = np.r_[0,lens.cumsum()[:-1]]
    target = dict(size=lens,st=st,y=torch.tensor(np.concatenate([y for _,y in feeds])),
                  base=torch.tensor(np.concatenate([s for s,_ in feeds]),dtype=torch.float64,requires_grad=True))
    target['x'] = torch.zeros_like(target['base'])
    frozen = torch.zeros_like(target['base'])
    ix, mask = base.clean_rows(np.arange(len(feeds)),target)
    actual = train.lambda_loss(torch.nn.Identity(),ix,mask,target,frozen)
    (grad,) = torch.autograd.grad(actual,target['base'])
    oracle = [reference(s,y) for s,y in feeds]
    expected = np.mean([r[0] for r in oracle])
    eg = np.concatenate([r[1] for r in oracle]) / len(feeds)
    risk_error = abs(float(actual.detach())-expected)
    grad_error = abs(grad.numpy()-eg).max()
    assert risk_error < 1e-7 and grad_error < 1e-7
    rng = np.random.default_rng(360319)
    # This numerical derivative keeps the ranks fixed even at an exact tie.
    h = 1e-5
    errors=[]
    for _ in range(8):
        direction = rng.normal(size=len(eg)); deriv=[]
        for sign in (1,-1):
            val=0.
            for a,(s,_),(_,_,w,pair) in zip(st,feeds,oracle):
                v = s + sign*h*direction[a:a+len(s)]
                val += w @ np.logaddexp(0.,v[pair[:,1]]-v[pair[:,0]])
            deriv.append(val/len(feeds))
        errors.append(abs((deriv[0]-deriv[1])/(2*h) - grad.numpy()@direction))
    assert max(errors)<3e-7
    return dict(feeds=len(feeds),rows=int(lens.sum()),pairs_enumerated=sum(len(q[-1]) for q in oracle),
                risk=float(actual.detach()),abs_risk_error=risk_error,max_abs_logit_gradient_error=float(grad_error),
                max_directional_finite_difference_error=float(max(errors)),padding_slots=int((~mask).sum()))


def tie_counts(scores, labels, starts, sizes, ids):
    feeds, mixed, positive_first, tied_pairs = 0,0,0,0
    for a,n in zip(starts[ids],sizes[ids]):
        s,y=scores[a:a+n],labels[a:a+n]
        order=np.argsort(-s,kind='stable')
        edges=np.flatnonzero(np.r_[True,np.diff(s[order])!=0,True])
        bands=zip(edges[:-1],edges[1:])
        flag=wrong=False
        for l,r in bands:
            if r-l>1:
                block=y[order[l:r]]
                k=int(block.sum())
                if k and k<len(block):
                    flag=True; tied_pairs+=k*(len(block)-k)
                    wrong |= np.any(np.diff(block.astype(int))<0)
        feeds+=len(edges)!=n+1
        mixed+=flag;positive_first+=wrong
    return dict(feeds=len(ids),any_tie_feeds=int(feeds),mixed_label_tie_feeds=int(mixed),
                mixed_label_tied_pairs=int(tied_pairs),wrong_if_input_stable_feeds=int(positive_first))


def run():
    torch.set_num_threads(2)
    with patch.object(base,'device',torch.as_tensor):
        cases=[([4.,1.,2.],[0,1,0]), ([3.,5.,1.,2.,4.],[1,0,1,1,0]),
               ([1.,1.,0.],[1,0,0]), ([1.,1.,1.,.2],[1,0,1,0]),
               ([1.,0.,-1.],[1,1,1]), ([1.,-.1],[0,0]), ([1.],[1])]
        cases=[(np.array(s),np.array(y)) for s,y in cases]
        synthetic={str(j):tensor_check([pair]) for j,pair in enumerate(cases)}
        synthetic['ragged_combined']=tensor_check(cases)
        selected={'personal':[],'covisit':[]}
        def trace(fn,name,at):
            def check(*args):
                selected[name].append(np.array(args[at],copy=True))
                return fn(*args)
            return check
        with patch.object(base,'calibration',trace(base.calibration,'personal',4)), \
             patch.object(base,'combine',trace(base.combine,'covisit',3)):
            target=base.protected_target(separate_calibration=True)
        use=target['use']; st=target['st']; n=target['size']; t=target['time']; u=target['uid']
        y=target['y'].numpy(); b=target['base'].numpy(); feeds=sup('val','feed')
        for k,a in [('feed',feeds),('size',n),('uid',u),('timestamp',t),('target',y)]:
            np.testing.assert_array_equal(a,sup('val',k))
        with np.load(PRIOR/'prep.npz') as z:
            prior=z['prior'][st]; official=z['b']
            assert np.array_equal(b[np.repeat(prior | (t>FIT_END),n)],official[np.repeat(prior | (t>FIT_END),n)])
        secondary=np.flatnonzero(prior); early=np.flatnonzero((t>FIT_END)&(t<=TUNE_END)); late=np.flatnonzero(t>TUNE_END)
        keys=np.where(u[use]>0,u[use],feeds[use]).astype('u8')
        groups=keys*np.uint64(11400714819323198485)>>63
        parts=[use[groups==j] for j in (0,1)]
        known=lambda v: np.unique(u[v][u[v]>0])
        inner=keys*np.uint64(15111065706836454659)>>63
        folds=[]
        for group in (0,1):
            for hold in (0,1):
                learn=use[(groups==group)&(inner!=hold)]
                apply=use[(groups==group)&(inner==hold)]
                for name in selected:
                    expected=np.zeros(len(t),bool);expected[learn]=True
                    np.testing.assert_array_equal(selected[name][group*2+hold],np.repeat(expected,n))
                assert not np.intersect1d(known(learn),known(np.r_[apply,parts[1-group]])).size
                folds.append(len(apply))
        assert folds==target['folds']
        assert (len(use),len(secondary),len(early),len(late))==(5006,2524,2069,4811)
        assert not np.intersect1d(known(parts[0]),known(parts[1])).size
        assert not np.intersect1d(known(use),known(np.r_[secondary,early,late])).size
        assert not np.intersect1d(known(secondary),known(np.r_[early,late])).size
        assert t[use].max()<t[secondary].min()<=t[secondary].max()<t[early].min()<=t[early].max()<t[late].min()
        ss,su=sup('source','timestamp'),sup('source','uid')
        src=np.flatnonzero(ss<=np.quantile(ss,.90,method='lower'))
        assert len(src)==len(np.unique(su[src]))==439815 and ss.max()<t.min()
        assert not np.intersect1d(su[src],known(np.arange(len(u)))).size
        safeguards=dict(
            usage={k:dict(feeds=len(a),known_unique_buyers=len(known(a)),unknown_buyers=int((u[a]<=0).sum()),
                          rows=int(n[a].sum()),min_timestamp=int(t[a].min()),max_timestamp=int(t[a].max()))
                   for k,a in [('direction_A',parts[0]),('direction_B',parts[1]),('secondary_calibration',secondary),
                               ('official_early',early),('official_late',late)]},
            source=dict(feeds=len(src),min_timestamp=int(ss[src].min()),max_timestamp=int(ss[src].max())),
            disjoint_known_buyers_checked=['group A vs B','target vs secondary and official','secondary vs official','source vs all'],
            unknown_identity='Unknown buyers are grouped by feed; independence across such feeds is unverifiable.',
            crossfit=dict(held_sizes=folds,fit_masks_verified=['personal','covisit'],
                description='Both meta layers for A and B use the opposite inner fold in the same outer group. Archived OOF inputs and historical constants are common.'))
        row_mask=[np.repeat(np.isin(np.arange(len(n)),ids),n) for ids in parts]
        all_item=sup('val','item')
        exact_items=[np.unique(all_item[r]) for r in row_mask]
        shared=np.intersect1d(*exact_items)
        shared_r=np.isin(all_item,shared)
        both_times=np.intersect1d(*[np.unique(t[ids]) for ids in parts])
        safeguards['common_environment']=dict(
            item_ids_each=[len(z) for z in exact_items],shared_distinct_item_ids=len(shared),
            candidate_rows_with_shared_id_fraction=[float(shared_r[r].mean()) for r in row_mask],
            feeds_with_any_shared_item=[int((np.add.reduceat(shared_r,st)[ids]>0).sum()) for ids in parts],
            shared_rounded_time_buckets=len(both_times),
            feeds_in_shared_time_buckets=[int(np.isin(t[ids],both_times).sum()) for ids in parts],
            inference='Groups are disjoint on observed buyer identities. Two estimates use the same time period, overlapping catalogue, source, and parameters. Their agreement cannot be interpreted as independent stochastic replications.')
        rng=np.random.default_rng(49596)
        pos=np.add.reduceat(y,st)
        real_samples=[]
        for part in [*parts,secondary,early,late]:
            for pool in [part[pos[part]==1],part[pos[part]>1]]:
                real_samples.append(rng.choice(pool,min(8,len(pool)),replace=False))
        real_ids=np.unique(np.concatenate(real_samples))
        real=tensor_check([(b[st[j]:st[j]+n[j]].astype('f8'),y[st[j]:st[j]+n[j]]) for j in real_ids])
        real.update(feed_id=[int(feeds[j]) for j in real_ids],multi_positive_feeds=int((pos[real_ids]>1).sum()))
        ties={name:tie_counts(b,y,st,n,ids) for name,ids in [('old_direction_target',use),('secondary',secondary),
               ('official_early',early),('official_late',late)]}
        # Compare all 5,006 direction feeds' parameter gradients against a per-feed NumPy oracle.
        # This linear head touches actual candidate features and uses zero residual initially.
        x=target['x'][:,[0,1,2,4]].double().contiguous()
        probe=torch.nn.Linear(4,1,bias=False).double()
        class Head(torch.nn.Module):
            def forward(self,values):
                return probe(values).squeeze(-1)
        z=lambda: torch.zeros_like(target['base'],dtype=torch.float64)
        with torch.no_grad(): probe.weight.zero_()
        probe_target={**target,'x':x,'base':target['base'].double()}
        params=dict(probe.named_parameters())
        vectors,risks=train.directions(Head(),probe_target,z(),parts,params)
        batch_check=[]
        for ids,estimated,risk in zip(parts,vectors,risks):
            gx=np.zeros(4); total=0.; num_pairs=0
            for j in ids:
                sl=slice(st[j],st[j]+n[j])
                val,g,_,_=reference(b[sl],y[sl],False)
                gx+=g@x[sl].numpy(); total+=val
                num_pairs+=int(pos[j]*(n[j]-pos[j]))
            dg=float(abs(gx/len(ids)-estimated[0].numpy().ravel()).max())
            dl=float(abs(total/len(ids)-risk))
            assert dg<1e-7 and dl<1e-7
            batch_check.append(dict(feeds=len(ids),pairs=num_pairs,risk=risk,abs_risk_error=dl,
                                    max_abs_parameter_gradient_error=dg))
        together=(vectors[0][0]*len(parts[0])+vectors[1][0]*len(parts[1]))/len(use)
        direct=(vectors[0][0]+vectors[1][0])/2
        direct_control=dict(weight_each_group_in_direct=[.5,.5],
                   weight_each_group_in_equal_feed_mean=[len(ids)/len(use) for ids in parts],
                   max_abs_difference_on_probe=float((direct-together).abs().max()))
        native={}
        for seed in (42,666):
            receipt=json.loads((HERE/f'training-{seed}.json').read_text())['real']
            assert receipt['calibration_folds']==folds
            initial=receipt['refresh'][0]
            errors=np.abs(np.asarray(initial['risks'])-risks)
            assert initial['step']==0 and max(errors)<1e-6
            native[seed]=dict(gpu_step_zero_risks=initial['risks'],max_abs_error=float(errors.max()))
    return dict(train_sha256=hashlib.sha256(Path(train.__file__).read_bytes()).hexdigest(),synthetic=synthetic,
                real=real,partition=safeguards,base_score_ties=ties,batch_accumulation=batch_check,
                direct_control=direct_control,native_gpu_receipt=native,min_real_base_score=float(b.min()),
                ranking='All swap weights hold the officially tie-broken positions fixed. Exchanging indistinguishable score values themselves leaves their official ranks unchanged.')


if __name__=='__main__':
    report=run()
    (HERE/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ('base_score_ties','batch_accumulation','direct_control')}))
