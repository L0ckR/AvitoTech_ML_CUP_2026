"""Replay the production ranker on whole menus and select equal-difficulty ordinary controls."""
import argparse
import json
import time

import numpy as np
import polars as pl
import torch

from neural_data import collate_feeds
from experiments.target_039.cross_seed_latents.extract_seed42 import SEED42
from experiments.target_039.position_permutation.refit.train import model_from, set_libraries
from ....bracketed_choices import native
from ....sequential_transducer.stage import inventory
from .source import WORK, write


def main(device):
    set_libraries(device)
    state = torch.load(SEED42,weights_only=True,map_location='cpu')
    model = model_from(state,device).eval()
    roster = pl.read_parquet(WORK/'roster.parquet')
    records = {r['feed_id']:r for r in roster.iter_rows(named=True)}
    paths = inventory('train')
    default = pl.read_parquet(native.PRIOR)
    captured = []
    hook = model.head[-1].register_forward_pre_hook(lambda _m,args:captured.append(args[0]))
    last = model.head[-1]
    checks, reference = [], []
    menus = rows = 0
    for block,(_,fold) in enumerate(native.groups()):
        done = WORK/f'encoded-{block}.npz'
        if done.exists():
            v = np.load(done)
            menus += len(v['feed'])
            rows += int(v['candidates'])
            continue
        raw, feats = WORK/f'raw-{block}.parquet', WORK/f'features-{block}.parquet'
        start = time.monotonic()
        while not feats.exists():
            if time.monotonic()-start>300: raise TimeoutError(f'Staging {feats}')
            time.sleep(1)
        data = native.read_block(raw,pl.read_parquet(feats),native.prior_for(fold,paths,default,False),state)
        size = np.diff(data.offsets)
        history = np.diff(data.history_offsets)
        ids = data.keys['item_id'].to_numpy()
        positions = data.positions.numpy()
        feeds = data.feeds['feed_id'].to_numpy()
        order = np.lexsort((size,history//32))
        rep = np.zeros((len(data),3,last.in_features),'f4')
        logits = np.zeros((len(data),3),'f4')
        control = np.zeros((len(data),3),'i4')
        rank = np.zeros((len(data),3),'i4')
        with torch.inference_mode():
            for g in range(0,len(data),24):
                chunk = order[g:g+24]
                input_ = collate_feeds([data[int(j)] for j in chunk])
                inputs = {k:v.to(device) for k,v in input_.items() if k not in ('target','position')}
                outputs = model(inputs)
                assert len(captured)==1
                z = captured.pop()
                pred = outputs.cpu().numpy()
                rel = []
                for j,m in enumerate(chunk):
                    orig = records[int(feeds[m])]
                    first,second = orig['a_slot'],orig['b_slot']
                    choices = np.array(orig['control_slots'])
                    start = int(data.offsets[m])
                    assert (ids[start+first],ids[start+second])==(orig['a_item'],orig['b_item'])
                    assert (positions[start+first],positions[start+second])==(orig['pos_a'],orig['pos_b'])
                    score = pred[j,:size[m]]
                    ix = np.lexsort((choices,np.abs(positions[start+choices]-orig['pos_b']),
                                     np.abs(score[choices]-score[second])))[0]
                    third = choices[ix]
                    rel.append([first,second,third])
                    control[m] = [third,ids[start+third],positions[start+third]]
                    rank[m] = (score[:,None] > score[rel[-1]][None,:]).sum(0)+1
                a = torch.arange(len(chunk),device=device)[:,None]
                k = torch.as_tensor(np.asarray(rel),dtype=torch.long,device=device)
                rep[chunk] = z[a,k].cpu().numpy()
                logits[chunk] = outputs[a,k].cpu().numpy()
                if g==0 and block%7==0:
                    j=int(chunk[0])
                    one=collate_feeds([data[j]])
                    keys={k:v.to(device) for k,v in one.items() if k not in ('target','position')}
                    solo=model(keys)
                    zh=captured.pop()
                    reference.append(float((solo[0,rel[0]]-outputs[0,rel[0]]).abs().max()))
                    reference.append(float((zh[0,rel[0]]-z[0,rel[0]]).abs().max()))
        recon=rep@last.weight.detach().cpu().numpy().ravel()+float(last.bias.detach().cpu().item())
        checks.append(float(abs(recon-logits).max()))
        assert checks[-1]<1e-4
        np.savez(done,feed=feeds,rep=rep,logits=logits,control=control,rank=rank,candidates=len(ids))
        menus+=len(feeds)
        rows+=len(ids)
        if block%10==0: print('encoded',block,menus,flush=True)
    hook.remove()
    assert menus==len(roster) and rows==roster['size'].sum()
    if reference: assert max(reference)<1e-4
    write('encoding',dict(menus=menus,rows=rows,checkpoint=str(SEED42),width=last.in_features,
                          head_logit_replay=max(checks,default=None),single_menu_replay=max(reference,default=None)))


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--device',default='cpu')
    main(args.parse_args().device)
