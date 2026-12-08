"""Jointly teach the FDX history encoder to rank the next item and the clicked offer."""
import hashlib
import json
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.model import Checkpoint, build_ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.paths import recipe_dir
from avito_ranker.training import train as native
from avito_ranker.training.predict import predict
from ..dec04_ensemble.mixer import HOST
from ..dec04_native.train import CAP, MAX_FEEDS, SIZE_EDGES, POS_EDGES, DIST_EDGES, nuisance, source_loss
from ..dec04_native.warm import SEED, read_cohorts
from ..dec04_native.warm_covis import SRC, OUT as CONTROL, inputs
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import write_array

OUT = HOST / 'dec05_joint'
PREFIX = 32
ORIGINS = (0, 4, 12, 24)
NEGATIVES = 12


def context(model, batch, feeds, starts, exclude=None):
    """Build the same history tokens from older events only, with the current user vector withheld."""
    device = batch.device
    end = batch.history_mask.shape[1]
    slots = starts[:, None] + torch.arange(PREFIX, device=device)
    index = slots.clamp(max=end - 1)
    real = batch.history_mask[feeds[:, None], index] & (slots < end)
    h = batch.history_unit[feeds[:, None], index]
    has = real & batch.history_has_embedding[feeds[:, None], index]
    if exclude is not None:
        real = real & ((h*exclude[:, None]).sum(-1) < .9999)
        has = has & real
    # Masked keys never participate in attention. Every query retains a constant user token.
    historical = SimpleNamespace(history_unit=h, user_unit=torch.zeros_like(batch.user_unit[feeds]),
        history_category=batch.history_category[feeds[:, None], index],
        history_has_embedding=has, history_event_type=batch.history_event_type[feeds[:, None], index],
        history_event_source=batch.history_event_source[feeds[:, None], index], history_mask=real)
    tokens, _ = model._context(historical)
    recency = torch.exp(-torch.arange(PREFIX, device=device).float()/10.) * real
    pooled = (tokens[:, 1:].float()*recency[:, :, None]).sum(1)/recency.sum(1, keepdim=True).clamp_min(.01)
    return .5*(tokens[:, 0].float()+pooled), has.sum(1)


class Readout(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        with torch.no_grad():
            nn.init.eye_(self.query.weight)

    def forward(self, model, query, vectors, categories):
        key = model.candidate_content(torch.cat((vectors, torch.zeros_like(vectors)), -1))
        key = key + model.category(categories)
        q = F.normalize(self.query(query).float(), dim=-1)
        return 12.*(F.normalize(key.float(), dim=-1)*q[:, None]).sum(-1)


def next_event(model, readout, batch, rng):
    n, h = batch.history_mask.shape
    if h < 4:
        return model.category.weight.sum()*0., 0
    origins = torch.tensor([o for o in ORIGINS if o+3<h], device=batch.device)
    feeds = torch.arange(n, device=batch.device).repeat_interleave(len(origins))
    positions = origins.repeat(n)
    target = batch.history_unit[feeds, positions]
    category = batch.history_category[feeds, positions]
    available = batch.history_has_embedding[feeds, positions]
    query, length = context(model, batch, feeds, positions+1, target)
    # Choose same-category competitors first, then fill small categories from the same slate.
    # An offer with the same vector as the historical target cannot become a negative.
    cand = batch.candidate_unit[feeds]
    ok = batch.candidate_mask[feeds] & ~batch.candidate_no_embedding[feeds]
    ok = ok & ((cand*target[:, None]).sum(-1)<.9999)
    in_cat = batch.candidate_category[feeds] == category[:, None]
    priority = torch.rand(ok.shape, generator=rng, device=batch.device) + 2.*in_cat
    idx = priority.masked_fill(~ok, -100.).topk(min(NEGATIVES, cand.shape[1]), dim=1).indices
    valid = ok.gather(1, idx)
    required = available & (length>=3) & (valid.sum(1)>=3)
    ix = torch.arange(len(feeds), device=batch.device)[:, None]
    examples = torch.cat((target[:, None], cand[ix, idx]), 1)
    cats = torch.cat((category[:, None], batch.candidate_category[feeds][ix, idx]), 1)
    logits = readout(model, query, examples, cats)
    logits = torch.cat((logits[:, :1], logits[:, 1:].masked_fill(~valid, -1.e4)), 1)
    losses = -F.log_softmax(logits, dim=1)[:, 0]
    return (losses*required).sum()/required.sum().clamp_min(1), int(required.sum())


def fit_model(model, head, cfg, history):
    metadata = read_feeds('train')
    panel, arms = read_cohorts()
    rel = arms['density']
    ids, prob = panel['roster'][rel], panel['prob'][rel]
    data = compact_subset(metadata, ids, cfg.view, torch.device('cuda'), history, scattered=True)
    inputs('train', data, ids)
    data.set_domain_mix(prob)
    idx = np.arange(len(ids))
    prior, fold = nuisance(metadata, dict(roster=ids, prob=prob), idx)
    edges = [torch.tensor(e, device='cuda') for e in (SIZE_EDGES, POS_EDGES, DIST_EDGES)]
    offset = torch.from_numpy(prior).cuda()
    p = torch.from_numpy(prob).cuda()
    fold = torch.from_numpy(fold.astype('i8')).cuda()
    recipe = native.TrainingRecipe.read(recipe_dir() / 'student_wide.toml')
    groups = [dict(params=[v for k, v in model.named_parameters() if not k.startswith('finetune_mlp.')], lr=3.e-5),
              dict(params=model.finetune_mlp.parameters(), lr=3.e-4), dict(params=head.parameters(), lr=5.e-4)]
    opt = torch.optim.AdamW(groups, weight_decay=.01)
    batches = data.plan_batches(idx, CAP, MAX_FEEDS, True, np.random.default_rng(SEED))
    torch.manual_seed(SEED)
    gen = torch.Generator(device='cuda').manual_seed(SEED+1)
    model.train()
    count = 0
    for i, group in enumerate(batches):
        b = data.gather(group, with_positions=True)
        click = source_loss(model, b, p, recipe, offset, fold, edges)
        # Keep dropout draws in the ranking branch aligned with the matched covis control.
        with torch.random.fork_rng(devices=[0]), torch.autocast('cuda', dtype=torch.bfloat16):
            torch.cuda.manual_seed(SEED+2+i)
            aux, valid = next_event(model, head, b, gen)
        count += valid
        loss = click + .18*aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([*model.parameters(), *head.parameters()], 1.)
        opt.step()
        if i%100==0 or i+1==len(batches):
            if not torch.isfinite(norm).item():
                raise ValueError('Nonfinite gradient')
            print(i+1, len(batches), float(click.detach()), float(aux.detach()), count, flush=True)
    receipt = dict(feeds=len(ids), steps=len(batches), prefix=PREFIX, origins=ORIGINS, valid_targets=count,
                   weight=.18, fidx_sha256=hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest())
    reference = json.loads((CONTROL/'results.json').read_text())
    assert receipt['fidx_sha256']==reference['fidx_sha256'] and len(ids)==reference['new_training_feeds']
    return receipt


@torch.inference_mode()
def affinity(model, head, split):
    pred = np.zeros(split.n_candidates, 'f4')
    model.eval()
    for group in split.plan_batches(np.arange(split.n_feeds), CAP, MAX_FEEDS):
        b = split.gather(group)
        feeds = torch.arange(len(group), device=b.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            query, length = context(model, b, feeds, torch.zeros_like(feeds))
            s = head(model, query, b.candidate_unit, b.candidate_category)
        s = s.masked_fill(b.candidate_no_embedding | (length==0)[:, None], 0.)
        pred[b.candidate_row[b.candidate_mask].cpu().numpy()] = s[b.candidate_mask].float().cpu().numpy()
    return pred


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    source = torch.load(SRC/'early.pt', map_location='cpu', weights_only=True)
    cfg = RankerConfig.from_dict(source['config'])
    history = source['record']['history']
    torch.manual_seed(SEED)
    model = build_ranker(Checkpoint(cfg, source['model']), n_finetune_extras=16).cuda()
    head = Readout(cfg.d_model).cuda()
    path = OUT/'joint.pt'
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        head.load_state_dict(state['head'])
        receipt = state['fit']
    else:
        receipt = fit_model(model, head, cfg, history)
        torch.save(dict(model=model.state_dict(), head=head.state_dict(), fit=receipt), OUT/'joint.tmp')
        (OUT/'joint.tmp').replace(path)
    torch.cuda.empty_cache()
    for s in ('val', 'test'):
        ev = load_split(s, cfg.view, torch.device('cuda'), history)
        inputs(s, ev, None)
        v = predict(model, ev, max_candidates=CAP, max_feeds=MAX_FEEDS, tf32=True)
        a = affinity(model, head, ev)
        if not (np.isfinite(v).all() and np.isfinite(a).all()):
            raise ValueError('Nonfinite prediction')
        write_array(OUT/f'joint-{s}.npy', v)
        write_array(OUT/f'affinity-{s}.npy', a)
        print(s, len(v), flush=True)
        del ev
    (OUT/'predictions.tmp').write_text(json.dumps(receipt, indent=2)+'\n')
    (OUT/'predictions.tmp').replace(OUT/'predictions.json')


if __name__ == '__main__':
    main()
