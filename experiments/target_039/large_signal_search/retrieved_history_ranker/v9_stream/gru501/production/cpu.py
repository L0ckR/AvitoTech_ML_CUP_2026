"""Two genuine CPU training stages, including bitwise replay of the first update after restart."""
import json
import time

import numpy as np
import torch

from . import worker as w
from ....collab_input import pair


def verify_state(a, b, key="root"):
    if isinstance(a, torch.Tensor):
        if not torch.equal(a, b):
            raise ValueError(f'Replay tensor differs at {key} shape={a.shape} max_diff={(a.double()-b.double()).abs().max()} NaNs={(~a.isfinite()).sum()}')
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError('Replay keys differ')
        for k in a:
            verify_state(a[k], b[k], f"{key}.{k}")
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise ValueError('Replay lengths differ')
        for i,(x,y) in enumerate(zip(a,b,strict=True)):
            verify_state(x,y, f"{key}.{i}")
    elif a != b:
        raise ValueError('Replay values differ')


def main():
    started = time.monotonic()
    settings = w.setup('cpu')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, opts = w.new_model('cpu')
    lib = w.learn.sources()[0]
    excluded = pair.excluded_buyers()
    bank = w.learn.train.vectors('train')
    path = w.CPUJOB
    path.mkdir(parents=True, exist_ok=True)
    recipe = dict(protocol_sha256=w.ev.sha(w.HERE/'protocol.md'), seed=w.SEED, architecture='v23_gru_cvnd', width=128)
    receipt_path = w.HERE/'cpu.json'
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if (receipt['protocol_sha256'] != recipe['protocol_sha256'] or not receipt['replay_bitwise']
                or w.ev.sha(path/'cpu.pt') != receipt['checkpoint_sha256']):
            raise ValueError('Existing CPU output does not match the checkpoint/recipe')
        from .predict import run
        run(0, 'cpu')
        return
    records, visits, step = [], [], 0
    proof = False
    if (path/"stage1.pt").is_file():
        state = w.packed.load(path/"stage1.pt")
        if state["recipe"] != recipe or state["index"] != 1 or state["records"][0]["part"] != 264:
            raise ValueError("CPU checkpoint belongs to another plan")
        w.load_into(state, model, opts)
        step, records = state["step"], state["records"]
        raw = w.learn.train.Shard("train", 264)
        allowed = np.flatnonzero(~np.isin(raw.uid, excluded))
        first_ids = np.sort(np.random.default_rng(w.SEED+264).choice(allowed,512,replace=False))
        first_feeds = raw.feed[first_ids]
        if w.learn.digest(first_feeds) != records[0]["feed_sha"]:
            raise ValueError("Source visit roster differs from checkpoint")
        visits.extend(first_feeds.tolist())
        normal = int(raw.size[first_ids].sum())
        print(dict(resumed_updates=step),flush=True)
    resumed_from_step = step
    for j, part in enumerate((264, 335)):
        if j < len(records):
            continue
        sh, ds = w.data.prepare('train', part, bank, 'cpu')
        w.fix_domain(ds)
        eligible = np.flatnonzero(~np.isin(sh.uid, excluded))
        ids = np.sort(np.random.default_rng(w.SEED+part).choice(eligible, 512, replace=False))
        actual = sh.feed[ids]
        if np.intersect1d(actual, visits).size:
            raise ValueError('Duplicate CPU feed across stages')
        visits.extend(actual.tolist())
        if j == 0:
            normal = w.learn.statistics(model.eval(), ds, ids, settings)
        batches = w.batch_order(ds, ids, j)
        totals = np.zeros(3)
        model.train()
        torch.manual_seed(777*w.SEED+j)
        for i, batch in enumerate(batches):
            if j == 1 and i == 1:
                # This state is continuous through update 20, including its optimizer moments.
                # An independent copy resumes from the same state for update 21.
                verify_path = path/'resume-audit.pt'
                w.learn.atomic_pt(verify_path, w.new_state(model, opts, recipe, j, step, records))
                rng = torch.get_rng_state()
                first = w.update(model, opts, ds, batch, step, settings, lib)
                other, alternate = w.new_model('cpu')
                w.load_into(w.packed.load(verify_path), other, alternate)
                other.train()
                torch.set_rng_state(rng)
                values = w.update(other, alternate, ds, batch, step, settings, lib)
                verify_state(first, values)
                verify_state(model.state_dict(), other.state_dict())
                verify_state([o.state_dict() for o in opts], [o.state_dict() for o in alternate])
                model, opts, proof = other, alternate, True
            else:
                values = w.update(model, opts, ds, batch, step, settings, lib)
            step += 1
            totals += values[:3]
            if i == 0 or (i+1)%5 == 0:
                print(dict(shard=part, update=i+1, of=len(batches), step=step, elapsed=time.monotonic()-started), flush=True)
        records.append(dict(part=part, updates=len(batches), feed_sha=w.learn.digest(actual), feeds=len(ids),
                       candidates=int(ds.M_np[ids].sum()), click_ce=float(totals[0]/len(ids)),
                       position_ce=float(totals[1]/len(batches)), microbatches=int(totals[2])))
        state = w.new_state(model, opts, recipe, j+1, step, records)
        w.learn.atomic_pt(path/f'stage{j+1}.pt', state)
        del ds, sh
    w.learn.atomic_pt(path/'cpu.pt', {k:v for k,v in state.items() if k!='optimizers'})
    result = dict(**recipe, cpu_updates=step, replay_bitwise=proof, normalization_candidates=normal,
                  rows=sum(r['candidates'] for r in records), feeds=len(visits), records=records,
                  checkpoint_path=str(path/'cpu.pt'), checkpoint_sha256=w.ev.sha(path/'cpu.pt'),
                  stage1_sha256=w.ev.sha(path/'stage1.pt'), stage2_sha256=w.ev.sha(path/'stage2.pt'),
                  resumed_from_step=resumed_from_step, replay_update=21, replay_cpu_threads=1,
                  elapsed_this_invocation_seconds=time.monotonic()-started)
    w.ev.write_report(w.HERE/'cpu.json', result)
    from .predict import run
    run(0, 'cpu')


if __name__ == '__main__':
    main()
