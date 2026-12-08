"""Run a matched GoalRank-inspired exact group-relative NDCG pilot."""

import json
from pathlib import Path
import time

import numpy as np
import polars as pl
from scipy.special import ndtri, softmax
import torch
from torch import nn

from experiments.neural_fulltrain_20261117.compare import digest, ordinal, paired_bootstrap, per_feed_ndcg
from experiments.target_039.retrieval.measure import FIT_END, KEYS, R02, TUNE_END, VAL, load_scores
from experiments.target_039.terminal_mask.measure import SID


OUT = Path('/tmp/avito-goalrank-039/corrected')
PROTOCOL = Path(__file__).with_name('protocol.json')
CACHE = Path('/tmp/avito-observation-neural-039')
TREES = Path('/tmp/avito-feature-set-039/trees.parquet')
P_ANCHOR = Path('solution/history-neural-fulltrain-r02/seed-666/pretrained.pt')
PREFIX, MAX_GROUP, EPOCHS, BATCH, SEED = 8, 10, 6, 128, 666
ARMS = ('goalrank','listnet','hard_group')


def load_inputs():
    scan=pl.scan_parquet(sorted((VAL/'impressions').glob('*.parquet')))
    raw=scan.select(*KEYS,'target').explode('item_id','target').sort(KEYS).collect()
    meta=scan.select('feed_id','user_id','timestamp').sort('feed_id').collect()
    n=len(raw)
    if n!=1389971 or raw.select(pl.struct(KEYS).n_unique()).item()!=n or not raw['target'].is_in([0,1]).all():
        raise ValueError('Exact official complete binary rows are required')
    cached=pl.read_parquet(CACHE/'validation.parquet').with_row_index('h_idx').sort(KEYS)
    trees=pl.read_parquet(TREES,columns=[*KEYS,'target','lightgbm']).sort(KEYS)
    for other in [cached,trees]:
        if not other.select(*KEYS,'target').equals(raw):
            raise ValueError('Saved input views have different keys or labels')
    prior=json.loads((CACHE/'manifest.json').read_text())
    if prior['anchor_sha256']!=digest(P_ANCHOR):
        raise ValueError('Expected the frozen P-only r02 head')
    feed,item,y=(raw[k].to_numpy() for k in (*KEYS,'target'))
    ids,starts,counts=np.unique(feed,return_index=True,return_counts=True)
    np.testing.assert_array_equal(ids,meta['feed_id'])
    before=meta['timestamp'].to_numpy()<=FIT_END
    if (int(before.sum()),int((~before).sum()))!=(7543,6880):
        raise ValueError('Exact train and held temporal populations required')
    fit_rows=np.repeat(before,counts)
    amounts=np.repeat(counts,counts)
    seed_rank=np.empty((n,3),dtype=np.float32)
    full_rank=np.empty(n,dtype=np.float32)
    for use,is_fit in [(fit_rows,True),(~fit_rows,False)]:
        scores=load_scores(raw.filter(pl.Series(use)),is_fit)
        local=np.stack([ordinal(feed[use],item[use],v) for v in scores.T],axis=1)
        seed_rank[use]=local
        full_rank[use]=ordinal(feed[use],item[use],local.mean(1))
    release=pl.read_parquet(R02/'ensemble-validation.parquet').sort(KEYS)
    if not release.select(*KEYS,'target').equals(raw.filter(pl.Series(~fit_rows))):
        raise ValueError('Original r02 scores differ from the held keys')
    np.testing.assert_array_equal(full_rank[~fit_rows],release['score'])
    baseline=ndtri((full_rank-.5)/amounts).astype(np.float32)
    seed_inputs=ndtri((seed_rank-.5)/amounts[:,None]).astype(np.float32)
    score_p=cached['raw'].to_numpy()
    score_t=trees['lightgbm'].to_numpy()
    extra=np.stack([score_p,score_t],axis=1)
    if not np.isfinite(extra).all():
        raise ValueError('Nonfinite auxiliary proposal generator')
    h=np.load(CACHE/'validation.npy',mmap_mode='r')
    if h.shape!=(n,128) or h.dtype!=np.float32:
        raise ValueError('Unexpected P hidden feature shape')
    left=np.lexsort((item,-full_rank,feed))
    width=np.minimum(PREFIX,counts)
    valid=np.arange(PREFIX)[None,:]<width[:,None]
    full_prefix=left[starts[:,None]+np.minimum(np.arange(PREFIX)[None,:],width[:,None]-1)]
    auxiliary_rank = np.stack([ordinal(feed,item,signal) for signal in extra.T],axis=1)
    auxiliary_input = ndtri((auxiliary_rank-.5)/amounts[:,None]).astype(np.float32)
    features=np.concatenate([h[cached['h_idx'].to_numpy()[full_prefix]],
                             seed_inputs[full_prefix],baseline[full_prefix,None],
                             auxiliary_input[full_prefix]],axis=2).astype(np.float32)
    # The auxiliary scores order only the existing proposal prefix.
    return raw,meta,(starts,counts),features,width,valid,full_prefix,baseline[full_prefix],full_rank,left,extra,before


def construct_groups(raw,prefix,width,extra):
    item=raw['item_id'].to_numpy()
    identity=np.arange(PREFIX,dtype=np.int64)
    group=np.broadcast_to(identity,(len(prefix),MAX_GROUP,PREFIX)).copy()
    use=np.zeros((len(prefix),MAX_GROUP),dtype=bool)
    for i,k in enumerate(width):
        candidate=[identity.copy()]
        for j in range(1,k):
            swapped=identity.copy()
            swapped[0],swapped[j]=swapped[j],swapped[0]
            candidate.append(swapped)
        current=prefix[i,:k]
        for signal in extra.T:
            reordered=identity.copy()
            reordered[:k]=np.lexsort((item[current],-signal[current]))
            if not any(np.array_equal(reordered,previous) for previous in candidate):
                candidate.append(reordered)
        group[i,:len(candidate)]=np.stack(candidate)
        use[i,:len(candidate)]=True
    if np.any(use.sum(axis=1)<2):
        raise ValueError('Expected a nontrivial set of alternative lists')
    return group,use


def proposal_rewards(y, fit_rows, starts, widths, prefix, prefix_width, baseline_order, group):
    discount=1/np.log2(np.arange(widths.max())+2.)
    choice=np.empty((len(fit_rows),MAX_GROUP),dtype=np.float64)
    for j,idx in enumerate(fit_rows):
        full_n=widths[idx]
        begin=starts[idx]
        k=prefix_width[idx]
        exact_labels=y[baseline_order[begin:begin+full_n]]
        np.testing.assert_equal(exact_labels[:k],y[prefix[idx,:k]])
        positives=int(exact_labels.sum())
        if positives<1:
            raise ValueError('Each fit reward must have positive IDCG')
        tail=discount[k:full_n]@exact_labels[k:]
        top=exact_labels[group[idx,:,:k]]@discount[:k]
        choice[j]=(tail+top)/discount[:positives].sum()
    if ((choice<0)|(choice>1+1e-12)).any():
        raise ValueError('Exact NDCG out of supported range')
    return choice


def fit_reward(y,fit_rows,starts,widths,prefix,prefix_width,baseline_order,group,use):
    choice = proposal_rewards(y, fit_rows, starts, widths, prefix, prefix_width, baseline_order, group)
    present=use[fit_rows]
    cardinality=present.sum(axis=1)
    reward_mean=np.where(present,choice,0).sum(axis=1)/cardinality
    centered=choice-reward_mean[:,None]
    sigma=np.sqrt(np.where(present,centered**2,0).sum(axis=1)/cardinality)
    has_signal=sigma>1e-12
    target=np.broadcast_to(np.arange(MAX_GROUP)==0,choice.shape).astype(np.float32)
    z=centered[has_signal]/sigma[has_signal,None]
    target[has_signal]=softmax(np.where(present[has_signal],z,-np.inf),axis=1)
    maximum=np.where(present,choice,-np.inf).max(axis=1)
    is_top=(choice>=maximum[:,None]-1e-12)&present
    hard=is_top/is_top.sum(axis=1)[:,None]
    metrics={
        'reward_input_feeds':len(fit_rows),'nonconstant_reward_groups':int(has_signal.sum()),
        'median_unique_proposals':float(np.median(cardinality)),
        'oracle_advantage_over_stock':float((maximum-choice[:,0]).mean()),
        'mean_reward_gap':float((maximum-np.where(present,choice,np.inf).min(axis=1)).mean()),
        'reward_standard_deviation_nonconstant_median':float(np.median(sigma[has_signal])),
    }
    return fit_rows[has_signal],target[has_signal],hard[has_signal].astype(np.float32),metrics


def proposal_log_probability(scores,permutations,valid,active):
    chosen=scores.masked_fill(~valid,-1e9)[:,None,:].expand(permutations.shape).gather(-1,permutations)
    normalizer=torch.logcumsumexp(chosen.flip(-1),dim=-1).flip(-1)
    log=(chosen-normalizer).masked_fill(~valid[:,None,:],0).sum(-1)
    return log.masked_fill(~active,-1e9)


def check_proposal_likelihood():
    value=torch.tensor([[0.2,0.9,-0.3]],dtype=torch.float64,requires_grad=True)
    perms=torch.tensor([[[1,0,2],[0,1,2],[2,0,1]]])
    valid=torch.ones(1,3,dtype=torch.bool)
    computed=proposal_log_probability(value,perms,valid,valid)[0]
    manual=[]
    for sequence in perms[0]:
        total=value.new_zeros(())
        for i in range(len(sequence)):
            total=total+value[0,sequence[i]]-torch.logsumexp(value[0,sequence[i:]],dim=0)
        manual.append(total)
    torch.testing.assert_close(computed,torch.stack(manual),atol=1e-12,rtol=0)
    torch.testing.assert_close(torch.autograd.grad(computed.mean(),value,retain_graph=True)[0],
                               torch.autograd.grad(torch.stack(manual).mean(),value)[0],atol=1e-12,rtol=0)


def fit_head(name, features, anchor, labels, valid, group, active, training, soft, hard):
    torch.manual_seed(SEED)
    width=features.shape[-1]
    model=nn.Sequential(nn.Linear(width,64),nn.GELU(),nn.Linear(64,1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    losses=[]
    rng=np.random.default_rng(SEED)
    for _ in range(EPOCHS):
        rows=rng.permutation(len(training))
        for i in range(0,len(rows),BATCH):
            rr=rows[i:i+BATCH]
            ix=training[rr]
            x=torch.from_numpy(features[ix])
            s=torch.from_numpy(anchor[ix])
            v=torch.from_numpy(valid[ix])
            g=torch.from_numpy(group[ix])
            can=torch.from_numpy(active[ix])
            y=torch.from_numpy(labels[ix])
            pred=s+model(x).squeeze(-1)
            if not losses:
                if not torch.equal(pred,s) or not torch.all(proposal_log_probability(pred,g,v,can).argmax(-1)==0):
                    raise ValueError('All arms must begin with exact old proposals')
            if name=='listnet':
                prob=torch.log_softmax(pred.masked_fill(~v,-1e9),dim=-1)
                loss=-(y*prob).sum(dim=-1)/y.sum(dim=-1)
            else:
                benchmark=torch.from_numpy(soft[rr] if name=='goalrank' else hard[rr])
                logprob=torch.log_softmax(proposal_log_probability(pred,g,v,can),dim=-1)
                loss=-(benchmark*logprob).sum(dim=-1)
            loss=loss.mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            losses.append(float(loss.detach()))
    return model.eval(),{'parameters':sum(p.numel() for p in model.parameters()),'updates':len(losses),
                         'mean_optimization_loss':float(np.mean(losses))}


@torch.inference_mode()
def infer(model,features,anchor,valid,group,active,ix):
    output=[]
    for i in range(0,len(ix),BATCH):
        chosen=ix[i:i+BATCH]
        s=torch.from_numpy(anchor[chosen])+model(torch.from_numpy(features[chosen])).squeeze(-1)
        prob=proposal_log_probability(s,torch.from_numpy(group[chosen]),torch.from_numpy(valid[chosen]),
                                      torch.from_numpy(active[chosen]))
        output.extend(prob.argmax(-1).numpy().tolist())
    return np.asarray(output,dtype=int)


def assess(raw,meta,fit,counts,full_rank,outputs,comparisons=None):
    held=np.flatnonzero(~fit)
    select=np.repeat(~fit,counts)
    y,f,i=(raw[k].to_numpy()[select] for k in ('target',*KEYS))
    reference=full_rank[select]
    base=per_feed_ndcg(f,y,reference)[1]
    sid=pl.read_parquet(SID).sort('feed_id')
    ids=meta['feed_id'].to_numpy()[held]
    np.testing.assert_array_equal(ids,sid['feed_id'])
    np.testing.assert_allclose(base,sid['r02'],rtol=0,atol=1e-12)
    c=counts[held]
    gate=(51<=c)&(c<=119)
    current=np.where(gate,sid['deployment_behavioral'],base)
    labels=raw.filter(pl.Series(select)).with_columns(*(pl.Series(k,v) for k,v in outputs.items()))
    values={'r02':base,'incumbent':current}
    for key,ranks in outputs.items():
        pred=per_feed_ndcg(f,y,ranks)[1]
        values[key]=pred
        values[f'sid_{key}']=np.where(gate,current,pred)
    users=meta['user_id'].to_numpy()[held]
    groups=np.where(users>0,users,-ids.astype(np.int64)-1)
    early=meta['timestamp'].to_numpy()[held]<=TUNE_END
    if comparisons is None:
        comparisons=[('goalrank','listnet'),('goalrank','hard_group'),('goalrank','r02'),
                     ('listnet','r02'),('hard_group','r02'),('sid_goalrank','sid_listnet'),
                     ('sid_goalrank','incumbent')]
    results={}
    for w,mask in [('early',early),('late',~early)]:
        results[w]={'feeds':int(mask.sum()),'ndcg':{k:float(a[mask].mean()) for k,a in values.items()},
                    'paired':{f'{a}_vs_{b}':paired_bootstrap((values[a]-values[b])[mask],groups[mask])
                              for a,b in comparisons}}
    return labels,results


def main():
    started=time.monotonic()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    check_proposal_likelihood()
    raw,meta,(starts,counts),features,width,valid,prefix,anchor,full_rank,base_order,aux,fit=load_inputs()
    group,active=construct_groups(raw,prefix,width,aux)
    base_fit=np.flatnonzero(fit)
    userid=meta['user_id'].to_numpy()
    known_held=np.unique(userid[(~fit)&(userid>0)])
    robust_fit=base_fit[~np.isin(userid[base_fit],known_held)]
    y=raw['target'].to_numpy()
    training,soft,hard,info=fit_reward(y,robust_fit,starts,counts,prefix,width,base_order,group,active)
    examples=features[training][valid[training]]
    mean=examples.mean(axis=0,dtype=np.float64).astype(np.float32)
    std=examples.std(axis=0,dtype=np.float64).astype(np.float32).clip(1e-5)
    features=(features-mean)/std
    np.clip(features,-10,10,out=features)
    if not np.isfinite(features).all():
        raise ValueError('Head input must be finite')
    labels=np.zeros(valid.shape,dtype=np.float32)
    labels[training]=y[prefix[training]].astype(np.float32)*valid[training]
    held_ix=np.flatnonzero(~fit)
    held_mask=np.repeat(~fit,counts)
    print(json.dumps(dict(stage='preflight',**info)),flush=True)
    scores,records,decisions={},{},{}
    for arm in ARMS:
        model,records[arm]=fit_head(arm,features,anchor,labels,valid,group,active,training,soft,hard)
        chosen=infer(model,features,anchor,valid,group,active,held_ix)
        ranking=full_rank.copy()
        prefix_choice=group[held_ix,chosen]
        for i,idx in enumerate(held_ix):
            length=width[idx]
            ranking[prefix[idx,prefix_choice[i,:length]]]=full_rank[prefix[idx,:length]]
        scores[arm]=ranking[held_mask]
        decisions[arm]={'nonidentity':int((chosen!=0).sum()),
                        'top1_changed':int((prefix_choice[:,0]!=0).sum())}
        print(json.dumps(dict(stage=arm,**records[arm],**decisions[arm])),flush=True)
    rows,result=assess(raw,meta,fit,counts,full_rank,scores)
    OUT.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(OUT/'held-ranking.parquet',compression='zstd')
    report=dict(protocol_sha256=digest(PROTOCOL),p_anchor_sha256=digest(P_ANCHOR),
                source_tree_scores_sha256=digest(TREES),removed_overlapping_fit_feeds=len(base_fit)-len(robust_fit),
                fit_information=info,training=records,held_decisions=decisions,validation=result,
                held_ranking_sha256=digest(OUT/'held-ranking.parquet'),elapsed_s=time.monotonic()-started)
    (OUT/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(phase='completed',elapsed_s=report['elapsed_s'])),flush=True)


if __name__=='__main__':
    main()
