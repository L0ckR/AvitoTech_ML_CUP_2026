"""Learn source-zero history tokens in cross-fitted frozen r02 models."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ....position_permutation.refit import train as native
from ...production_budget_audit.forward.replay import layout
from ...sequential_transducer.context_readout.fit import make_baseline
from neural_data import FeedData

HERE = Path(__file__).resolve().parent
WORK = Path('/tmp/avito-source-zero-token')
ARMS = ('one_real','one_sham','two_real','two_sham')
BATCH = 32
EPOCHS = 3


def quotas(source, event, padding, mixed, code):
    # ID 0 means no learned addition; 1/2 are the two kinds of valid zero.
    rows, length = source.shape
    active = (source == 0) & ~padding
    group = active.long() * (1 + mixed[event].long())
    j = torch.arange(length, device=source.device).expand(rows, -1)
    start = (j // 16) * 16
    count = ((~padding).sum(1, keepdim=True)-start).clamp(1,16)
    # Each nontrivial block has a nonzero deterministic rotation. Final padded
    # tokens remain inactive and never donate a token back to a real event.
    shift = 1 + (code[:, None] + 13*(j//16)) % (count-1).clamp_min(1)
    perm = (start+(j-start+shift)%count).clamp(max=length-1)
    sham = group.gather(1, perm).masked_fill(padding, 0)
    return group, sham


def apply(model, batch, group, param):
    if len(param) == 1:
        group = (group>0).long()
    table = torch.cat((torch.zeros_like(param[:1]), param))
    def insert(module, args, output):
        return output + F.embedding(group, table)
    hook = model.event_source.register_forward_hook(insert)
    try:
        return model(batch)
    finally:
        hook.remove()


def batches(indices, fold, sizes, history, rng):
    result = []
    for g in np.unique(fold[indices]):
        selected = indices[fold[indices] == g]
        if rng is not None:
            selected = rng.permutation(selected)
        order = np.lexsort((history[selected]//48, sizes[selected]//64))
        sorted_rows = selected[order]
        for start in range(0, len(sorted_rows), BATCH):
            result.append((g, sorted_rows[start:start+BATCH]))
    if rng is not None:
        rng.shuffle(result)
    return result


def prepare(device, split):
    state = native.load_state(666)
    if split == 'val':
        data = native.prepare_validation(state)[0]
    else:
        data = FeedData(Path('/tmp/avito-ml-cup-2026/neural-raw/test'),history_limit=256,
                        features=native.FEATURES/split, prior_table=native.PRIOR, feature_names=state['feature_names'])
    keys, order, archive, fold, _, cp, _ = layout(data, split)
    models, normal = {}, {}
    for g, path in cp.items():
        state = torch.load(path, map_location='cpu', weights_only=True)
        model = native.model_from(state, device).eval().requires_grad_(False)
        assert torch.count_nonzero(model.event_source.weight[0]) == 0
        models[g] = model
        normal[g] = state['normalization']
    return data, keys, order, archive, fold, models, normal


def getbatch(data, pick, norm, mixed, device):
    data.set_normalization(norm)
    batch = native.device_batch([data[int(h)] for h in pick], device)
    batch.pop('target',None)
    source = batch['history_source']
    groups = quotas(source, batch['history_type'], batch['history_padding'], mixed,
                    torch.as_tensor(data.feeds['feed_id'].to_numpy()[pick].astype('i8'),device=device))
    rows = np.concatenate([np.arange(data.offsets[h],data.offsets[h+1]) for h in pick])
    return batch, groups, rows


def fit(device, prepared):
    data, keys, order, _, fold, models, normal = prepared
    d, baseline, fitrow, _ = make_baseline()
    np.testing.assert_array_equal(keys['feed_id'],d['f'])
    np.testing.assert_array_equal(keys['item_id'],d['i'])
    y = data.targets.numpy()
    base = np.empty_like(baseline)
    use = np.empty(len(base),bool)
    use[order] = fitrow
    base[order] = baseline
    np.testing.assert_array_equal(y[order],d['y'])
    size, nh = np.diff(data.offsets), np.diff(data.history_offsets)
    chosen = np.flatnonzero(use[data.offsets[:-1]])
    assert len(chosen)==5006 and not np.any(fold[chosen]==3)
    hfit = np.repeat(use[data.offsets[:-1]], nh)
    hsource = data.history_codes['source'].numpy()[hfit]
    htype = data.history_codes['type'].numpy()[hfit]
    totals = np.bincount(htype, minlength=128)
    zero = np.bincount(htype[hsource==0], minlength=128)
    mixed = torch.as_tensor((zero>0)&(zero<totals),device=device)
    params = {name:torch.nn.Parameter(torch.zeros((1 if name.startswith('one') else 2,128),device=device)) for name in ARMS}
    opts = {k:torch.optim.AdamW([p],lr=.04,weight_decay=0.) for k,p in params.items()}
    curves = []
    rng = np.random.default_rng(41917)
    for epoch in range(EPOCHS):
        stats = np.zeros(len(ARMS))
        schedule = batches(chosen,fold,size,nh,rng)
        for g, pick in schedule:
            model = models[g]
            batch, group, rows = getbatch(data,pick,normal[g],mixed,device)
            valid = ~batch['candidate_padding']
            with torch.no_grad():
                raw = model(batch)
                offset = torch.zeros_like(raw)
                target = torch.zeros_like(raw)
                offset[valid] = torch.as_tensor(base[rows],device=device)
                target[valid] = torch.as_tensor(y[rows],device=device)
                target /= target.sum(1,keepdim=True)
            for j,(name, p) in enumerate(params.items()):
                opt = opts[name]
                opt.zero_grad(set_to_none=True)
                altered = apply(model,batch,group[name.endswith('sham')],p)
                logits = (offset+(altered-raw)).masked_fill(~valid,-1e9)
                ce = -(target*logits.log_softmax(1)).sum(1).mean()
                loss = ce + .0001*p.square().mean()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    p.mul_((8/p.norm(dim=1,keepdim=True).clamp_min(1e-8)).clamp(max=1))
                stats[j] += float(ce.detach())*len(pick)
        curves.append(dict(zip(ARMS,(stats/len(chosen)).tolist())))
        print('epoch',epoch+1,curves[-1],flush=True)
    WORK.mkdir(exist_ok=True,parents=True)
    torch.save({'mixed':mixed.cpu(),'params':{k:p.detach().cpu() for k,p in params.items()}},WORK/'tokens.pt')
    note = dict(fit_feeds=len(chosen),fit_occurrences=len(htype),source_zero=int(zero.sum()),by_type={
                    str(t):{'total':int(totals[t]),'source_zero':int(zero[t])} for t in np.where(totals)[0]},
                epochs=EPOCHS,learning_rates=.04,cross_entropies=curves,
                token_norms={k:p.detach().norm(dim=1).tolist() for k,p in params.items()},
                sha256=hashlib.sha256((WORK/'tokens.pt').read_bytes()).hexdigest())
    (HERE/'training.json').write_text(json.dumps(note,indent=2)+'\n')


@torch.no_grad()
def infer(device, split, prepared):
    data, keys, order, archive, fold, models, normal = prepared
    state = torch.load(WORK/'tokens.pt',map_location=device,weights_only=True)
    mixed = state['mixed']
    params = state['params']
    dest = WORK/split
    dest.mkdir(exist_ok=True,parents=True)
    keys.write_parquet(dest/'keys.parquet')
    targets = [('native',None,False)]
    targets += [(k,k,k.endswith('sham')) for k in ARMS]
    targets += [(k+'_swapped',k,True) for k in ('one_real','two_real')]
    output = {k:np.empty(len(keys),'f4') for k,_,_ in targets}
    size,nh = np.diff(data.offsets),np.diff(data.history_offsets)
    for g,pick in batches(np.arange(len(data)),fold,size,nh,None):
        batch,groups,rows = getbatch(data,pick,normal[g],mixed,device)
        valid = ~batch['candidate_padding']
        for name,k,swap in targets:
            model = models[g]
            v = model(batch) if k is None else apply(model,batch,groups[int(swap)],params[k])
            output[name][rows] = v[valid].cpu().numpy()
    ref = archive['score'].to_numpy()
    rmse = float(np.mean((output['native'][order]-ref)**2)**.5)
    assert rmse < 1e-5
    for name,v in output.items():
        assert np.isfinite(v).all()
        np.save(dest/(name+'.npy'),v[order])
    (HERE/(split+'-forward.json')).write_text(json.dumps(dict(rows=len(keys),feeds=len(data),archive_rmse=rmse),indent=2)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('action',choices=['train','test'])
    a.add_argument('--device',default='cuda')
    args=a.parse_args()
    native.set_libraries(args.device)
    split = 'val' if args.action=='train' else 'test'
    p=prepare(args.device,split)
    if args.action=='train':
        fit(args.device,p)
    infer(args.device,split,p)
