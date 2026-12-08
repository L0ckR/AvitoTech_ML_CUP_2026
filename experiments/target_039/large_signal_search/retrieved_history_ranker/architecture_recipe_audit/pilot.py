"""Compare the archived v9 and Cd-F6 rankers with fixed tensors and independent source buyers."""
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from .. import evaluate as ev, train
from ..performance_audit.packing import bench, group
from ..performance_audit.source_holdout import compact, v9 as holdout
from ..v9_stream import data, learn
from ..v9_stream.gru501 import model as gru
from ..v9_stream.gru501.production import worker

HERE = Path(__file__).resolve().parent
ARMS = ('v9_adamw', 'f6_adamw', 'f6_muon')
ROOT = train.WORK / 'architecture-recipe-audit'


def f6_model(lib=None):
    source, _, _, names = data.sources()
    lib = source if lib is None else lib
    fields = list(names.POPULARITY_INPUTS + names.FEED_CONTEXT_INPUTS)
    return lib.Ranker(d=128, heads=4, hist_layers=1, blocks=2, drop=.1, use_hist=True,
                      use_set=True, use_pos_tower=False, aux_pos=True, ff=2, sim_bias=1,
                      domain=True, xt_names=fields, n_dense=lib.N_DENSE+2+len(fields)+4,
                      arch='tf', xt_rel=[0,3], xt_idcols=list(range(8)),
                      attn_gate=True, split_kv=True, retr_m=16)


def source():
    stage = json.loads((bench.HERE/'stage.json').read_text())
    datasets, users, feeds = [], [], []
    for row in stage['parts']:
        part = row['part']
        ds, keys = bench.load_part('random', part, row['samples']['random']['native_sha'])
        sh = train.Shard('train', part)
        local = keys['local_feed'].numpy()
        np.testing.assert_array_equal(sh.feed[local], keys['feed'].numpy())
        np.testing.assert_array_equal(sh.iid[keys['local_candidate'].numpy()], keys['item'].numpy())
        users.extend(sh.uid[local])
        feeds.extend(sh.feed[local])
        datasets.append(ds)
    merged = group.concatenate(datasets)
    worker.fix_domain(merged)
    return merged, np.asarray(users), np.asarray(feeds)


def batches(ds, seed):
    parts = []
    for ids in ds.batches(np.arange(len(ds.M_np)), shuffle=True, rng=np.random.default_rng(seed)):
        parts.extend(ids[i:i+32] for i in range(0,len(ids),32))
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)),np.arange(len(ds.M_np)))
    return parts


def new_arm(arm, moments):
    torch.manual_seed(23)
    model = data.source_model() if arm.startswith('v9') else f6_model()
    expected = 867306 if arm.startswith('v9') else 1006199
    assert sum(p.numel() for p in model.parameters()) == expected
    model.set_norm(*moments)
    if arm.endswith('muon'):
        opts = gru.optimizers(model, .001)
    else:
        groups = [dict(params=[p for n,p in model.named_parameters() if (p.ndim>=2 and 'emb' not in n)==flag],
                       weight_decay=.02 if flag else 0.) for flag in (True,False)]
        opts = (torch.optim.AdamW(groups, lr=.001, betas=(.9,.98)),)
    return model, opts


def fit(model, opts, ds, plan, lib):
    model.train()
    total = 0.
    for step, ids in enumerate(plan):
        torch.manual_seed(27000+step)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
            for pg in opt.param_groups:
                pg['lr'] = .001*(step+1)/500
        mass = ds.dom[ids,0].sum().clamp_min(1e-6)
        for small in data.microbatches(ds,ids,2048,16):
            b = ds.gather(small,with_pos=True)
            score = model(b,model.dense(b),use_pos=True)
            click, aux = worker.losses(score,model.aux_out,b,mass,lib)
            (click+.5*aux).backward()
            total += float(click.detach())*512
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        for opt in opts:
            opt.step()
    return total/len(ds.M_np)


@torch.inference_mode()
def predict(model, sh, ds, selected):
    model.eval()
    model.infer_domain=1
    result = np.full(len(sh.iid),np.nan,'f4')
    for ids in ds.batches(selected,shuffle=False):
        for part in data.microbatches(ds,ids,2048,16):
            b = ds.gather(part)
            assert not any(k in b for k in ('pos','y','dom'))
            logits = model(b, model.dense(b))[b['cmask']]
            result[b['ci'][b['cmask']].numpy()] = logits.numpy()
    return result


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision('highest')
    ROOT.mkdir(exist_ok=True)
    lib = data.sources()[0]
    norm_path = learn.ROOT/'v9-adam23-gpu'/'512.pt'
    state = torch.load(norm_path,map_location='cpu',weights_only=True)['model']
    moments = (state['f_mean'], state['f_std'])
    ds, users, feeds = source()
    plan = batches(ds,23)
    with np.load(compact.ROSTER) as src: roster = dict(src)
    assert not np.intersect1d(users,roster['user_id']).size
    assert not np.intersect1d(feeds,roster['feed_id']).size
    high = np.flatnonzero(roster['primary'])
    other = np.random.default_rng(113).choice(np.flatnonzero(~roster['primary']),len(high),replace=False)
    picked = np.sort(np.r_[high,other])
    with np.load(compact.TRUTH) as src: truth = dict(src)
    receipt = json.loads(compact.RECEIPT.read_text())
    for path,k in ((compact.TRUTH,'truth_sha'),(compact.ROSTER,'roster_sha'),(compact.COMPACT,'compact_sha')):
        assert ev.sha(path)==receipt[k]
    sh, blind = holdout.prepared()
    np.testing.assert_array_equal(truth['f'],np.repeat(sh.feed,sh.size))
    np.testing.assert_array_equal(truth['i'],sh.iid)
    np.testing.assert_array_equal(roster['feed_id'],sh.feed)
    report = dict(protocol_sha=ev.sha(HERE/'protocol.md'), normalization_checkpoint_sha=ev.sha(norm_path),
                  stage_sha=ev.sha(bench.HERE/'stage.json'), source_check=receipt['truth_sha'],
                  train_feeds=len(ds.M_np), train_candidates=int(ds.M_np.sum()), buyer_overlap=0,
                  train_history_gt128=int((ds.H_np>128).sum()),train_tail_events=int(np.maximum(ds.H_np-128,0).sum()),
                  train_feed_sha=learn.digest(feeds), schedule_sha=learn.digest(np.concatenate(plan)),
                  eval_feed_sha=learn.digest(sh.feed[picked]), steps=len(plan), train_seed=23, arms={})
    judge=ev.official_scorer()
    ref={}
    for arm in ARMS:
        model, opts = new_arm(arm,moments)
        started=monotonic()
        loss=fit(model,opts,ds,plan,lib)
        elapsed=monotonic()-started
        scores=predict(model,sh,blind,picked)
        wanted=np.isin(truth['f'],sh.feed[picked])
        assert np.array_equal(np.isfinite(scores),wanted)
        metrics={}
        for key,subset in [('primary',high),('other',other),('combined',picked)]:
            keep=np.flatnonzero(np.isin(truth['f'],sh.feed[subset]))
            r=keep[np.lexsort((truth['i'][keep],truth['f'][keep]))]
            y=truth['y'][r]
            result=ev.assess(scores[r],truth['f'][r],truth['i'][r],y,judge)
            if arm==ARMS[0]: ref[key]=result
            metrics[key]=dict(feeds=len(subset), rows=len(r), ndcg=float(result['ndcg'].mean()),
                              comparison_vs_v9=ev.compare(result,ref[key],y))
        report['arms'][arm]=dict(click_loss=loss,train_seconds=elapsed,official=metrics,
            score_sha=learn.digest(scores[wanted]),parameters=sum(p.numel() for p in model.parameters()))
        ev.write_report(HERE/'pilot.json',report)
        print(arm,len(plan),metrics['primary']['ndcg'],metrics['other']['ndcg'],elapsed,flush=True)


if __name__=='__main__': main()
