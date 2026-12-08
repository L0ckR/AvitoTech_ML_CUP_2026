"""Train the independent source GRU with feed-normalized click and production-weighted position losses."""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from ... import data, learn
from ...full_epochs import lock
from ...packed61 import worker as packed
from ...prefetch import Window
from .... import evaluate as ev
from ....performance_audit.packing import group
from ....train_collab import export as donor
from ..model import ranker, optimizers

HERE = Path(__file__).resolve().parent
JOB = learn.ROOT / 'gru501-cvnd'
CPUJOB = learn.ROOT / 'gru501-cvnd-cpu'
SEED = 501
WIDTH = 8


def setup(device):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high' if device == 'cuda' else 'highest')
    if device == 'cuda':
        learn.configure_cuda(device, 10)
    return SimpleNamespace(device=device, micro_slots=4096 if device == 'cuda' else 1024,
                           micro_feeds=48 if device == 'cuda' else 12)


def new_model(device):
    torch.manual_seed(SEED)
    model = ranker(trajectory=False).to(device)
    return model, optimizers(model, .002)


def fix_domain(ds):
    ds.dom[ds.M < 50] = ds.dom.new_tensor([1., 0., 0.])


def batch_order(ds, eligible, index):
    batches = ds.batches(eligible, shuffle=True, rng=np.random.default_rng(137 * SEED + index))
    if not np.array_equal(np.sort(np.concatenate(batches)), np.sort(eligible)):
        raise ValueError('Repeat or omission in the packed source visits')
    return batches


def losses(score, aux_score, b, mass, lib):
    mask = b['cmask']
    click = lib.listwise_loss(score, b['y'], mask, norm='feed', denom=512)
    target = (-b['pos'].float() / 10.).masked_fill(~mask, -1e4).softmax(1) * mask
    pos_logp = aux_score.masked_fill(~mask, -1e4).log_softmax(1)
    position = (-(target * pos_logp).sum(1) * b['dom'][:, 0]).sum() / mass
    return click, position


def amp(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device == 'cuda' else nullcontext()


def update(model, opts, ds, ids, step, settings, lib):
    lr = .002 * min((step + 1) / 500, 1.)
    for opt in opts:
        for pg in opt.param_groups:
            pg['lr'] = lr
        opt.zero_grad(set_to_none=True)
    micro = data.microbatches(ds, ids, settings.micro_slots, settings.micro_feeds)
    mass = ds.dom[torch.as_tensor(ids, device=ds.device), 0].sum().clamp_min(1e-6)
    loss = torch.zeros(2, device=ds.device)
    for subset in micro:
        b = ds.gather(subset, with_pos=True)
        dense = model.dense(b)
        with amp(settings.device):
            score = model(b, dense, use_pos=True)
        primary, position = losses(score, model.aux_out, b, mass, lib)
        (primary + .5 * position).backward()
        loss += torch.stack((primary.detach() * 512, position.detach()))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    for opt in opts:
        opt.step()
    return [*loss.tolist(), len(micro), float(norm)]


def load_into(saved, model, opts):
    if len(saved['optimizers']) != 2 or saved['step'] < 1:
        raise ValueError('Invalid two-optimizer checkpoint')
    adam, muon = saved['optimizers']
    if not adam['state'] or not muon['state'] or any(int(s['step']) != saved['step'] for s in adam['state'].values()):
        raise ValueError('Adam step differs from the stored training step')
    if any('momentum_buffer' not in s for s in muon['state'].values()):
        raise ValueError('Missing Muon momentum')
    model.load_state_dict(saved['model'])
    for opt, state in zip(opts, saved['optimizers'], strict=True):
        opt.load_state_dict(state)


def new_state(model, opts, recipe, index, step, records):
    return dict(model=model.state_dict(), optimizers=[opt.state_dict() for opt in opts],
                recipe=recipe, index=index, step=step, records=records)


def commit(folder, state):
    learn.atomic_pt(folder / 'resume.pt', state)
    derive(folder, state)


def derive(folder, state):
    index = state['index']
    if index in (128, 512):
        boundary = folder / f'{index}.pt'
        if boundary.exists():
            old = packed.load(boundary)
            if old['recipe'] != state['recipe'] or old['step'] != state['step'] or any(
                not torch.equal(old['model'][k], v.cpu()) for k, v in state['model'].items()
            ):
                raise ValueError('Conflict in published model boundary')
        else:
            learn.atomic_pt(boundary, {k:v for k,v in state.items() if k != 'optimizers'})
    ev.write_report(folder / 'progress.json', dict(index=index, step=state['step'], last=state['records'][-1],
                    protocol_sha256=state['recipe']['protocol_sha256']))


def specification():
    ref, order, steps, feeds, rows, excluded = packed.specification()
    order, steps, feeds, rows = order[:512], steps[:64], feeds[:64], rows[:64]
    recipe = dict(architecture='v23_gru_cvnd', seed=SEED, pack_width=WIDTH, external_fields=28,
                  protocol_sha256=ev.sha(HERE/'protocol.md'), order_sha=learn.digest(np.asarray(order, '<i4')),
                  epoch_updates=int(sum(steps)), lr=.002, normalization_first_shard_visits=512,
                  optimizer=['AdamW','Muon'], source_blobs=ref['native_source'], excluded_sha=ref['excluded_sha'],
                  donor_archive_sha=ref['donor_archive_sha'], source_eligible_sha=ref['source_eligible_sha'])
    return recipe, order, steps, feeds, rows, excluded


def run(end, device):
    if device != 'cuda' or not 0 < end <= 512 or end % WIDTH:
        raise ValueError('Production expects 8-shard CUDA boundaries through one source epoch')
    settings = setup(device)
    JOB.mkdir(parents=True, exist_ok=True)
    with lock(JOB/'training.lock'):
        recipe, order, steps, feeds, rows, excluded = specification()
        model, opts = new_model(device)
        start = step = 0
        records = []
        if (JOB/'resume.pt').exists():
            state = packed.load(JOB/'resume.pt')
            start, step, records = state['index'], state['step'], state['records']
            if (recipe != state['recipe'] or start != WIDTH*len(records) or step != sum(steps[:len(records)])
                or any((r['parts'], r['feeds'], r['candidates'], r['updates']) !=
                       (order[j*WIDTH:(j+1)*WIDTH], int(feeds[j]), int(rows[j]), int(steps[j]))
                       for j,r in enumerate(records))):
                raise ValueError('Roster or counters do not match resume')
            load_into(state, model, opts)
            derive(JOB, state)
            del state
        if start >= end:
            return
        lib = learn.sources()[0]
        bank = learn.train.vectors('train')
        with Window(JOB, order, start, end, 4) as window:
            stream = iter(window)
            for index in range(start, end, WIDTH):
                ready = monotonic()
                chunks, eligible_masks, feed_keys, donor_shas = [], [], [], []
                normal_rows = 0
                for part in order[index:index+WIDTH]:
                    actual, cache = next(stream)
                    if actual != part:
                        raise ValueError('Wrong native shard from prefetch')
                    sh, ds = data.prepare('train', part, bank, device, context_root=cache)
                    fix_domain(ds)
                    mask = ~np.isin(sh.uid, excluded)
                    if index == 0 and not chunks:
                        normal_rows = learn.statistics(model.eval(), ds, np.flatnonzero(mask), settings)
                    chunks.append(ds)
                    eligible_masks.append(mask)
                    feed_keys.append(sh.feed[mask])
                    donor_shas.append(ev.sha(donor.path(part)))
                ds = group.concatenate(chunks)
                del chunks, sh
                eligible = np.flatnonzero(np.concatenate(eligible_masks))
                batches = batch_order(ds, eligible, index)
                j = index // WIDTH
                nrows = int(ds.M_np[eligible].sum())
                if (len(batches), len(eligible), nrows) != (int(steps[j]), int(feeds[j]), int(rows[j])):
                    raise ValueError('Source group coverage differs from fixed schedule')
                prepared = monotonic()
                torch.manual_seed(777*SEED+index)
                model.train()
                totals = np.zeros(3)
                ordered = sha256()
                for delta, ids in enumerate(batches, 1):
                    values = update(model, opts, ds, ids, step, settings, lib)
                    totals += values[:3]
                    ordered.update(np.array([len(ids)], '<i4').tobytes())
                    ordered.update(ids.astype('<i4', copy=False).tobytes())
                    step += 1
                    if delta == 1 or delta % 10 == 0:
                        ev.write_report(JOB/'working.json', dict(index=index, parts=order[index:index+WIDTH],
                            step=step, updates_done=delta, updates_total=len(batches), seconds=monotonic()-ready))
                record = dict(index=index+WIDTH, parts=order[index:index+WIDTH], step=step, updates=len(batches),
                    feeds=len(eligible), candidates=nrows, microbatches=int(totals[2]), click_ce=float(totals[0]/len(eligible)),
                    aux_ce=float(totals[1]/len(batches)), normal_rows=normal_rows, donor_shas=donor_shas,
                    feed_sha=learn.digest(np.concatenate(feed_keys)), order_sha=ordered.hexdigest(),
                    prepare_seconds=prepared-ready, train_seconds=monotonic()-prepared)
                records.append(record)
                commit(JOB, new_state(model, opts, recipe, index+WIDTH, step, records))
                print(record, flush=True)
                del ds


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--end', type=int, required=True)
    cli.add_argument('--device', default='cuda')
    args = cli.parse_args()
    run(args.end, args.device)
