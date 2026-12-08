"""History-only contrast at pretraining time; shares all parameters with HistoryRanker."""

import torch
from torch.nn import functional as F

CONTEXT_END = 33
NEGATIVE_END = 65
TEMPERATURE = 0.10


@torch.no_grad()
def _history_task(batch):
    """Select a positive, an older context, and one distinct older same-category decoy."""
    history = batch["history_embeddings"][:, :NEGATIVE_END].float().contiguous()
    if history.size(1) <= CONTEXT_END:
        return None
    category = batch["history_category"][:, :NEGATIVE_END]
    valid = ~batch["history_padding"][:, :NEGATIVE_END] & history.ne(0).any(-1)
    context = history[:, 1:CONTEXT_END]
    context_valid = valid[:, 1:CONTEXT_END]
    target = history[:, :1]
    pool = history[:, CONTEXT_END:]
    eligible_decoy = valid[:, CONTEXT_END:] & category[:, CONTEXT_END:].eq(category[:, :1])

    # p=0 counts unequal components exactly for the supplied int8 vectors.
    # Different item IDs can have identical vectors and are also excluded.
    context_matches = torch.cdist(context, context, p=0).eq(0)
    duplicate = (context_matches.tril(-1) & context_valid[:, None, :]).any(-1)
    context_valid = context_valid & ~duplicate
    repeats_target = ((context == target).all(-1) & context_valid).any(-1)
    matching = torch.cdist(pool, history[:, :CONTEXT_END], p=0).eq(0)
    eligible_decoy &= ~(matching & valid[:, None, :CONTEXT_END]).any(-1)
    usable = valid[:, 0] & category[:, 0].gt(0) & ~repeats_target & context_valid.any(-1) & eligible_decoy.any(-1)
    selected = torch.nonzero(usable).flatten()
    if selected.numel() == 0:
        return None

    # Choose the plausible old alternative closest to the centroid of the query
    # history, independent of learned weights, target embedding and later events.
    directions = F.normalize(context, dim=-1)
    centroid = F.normalize((directions * context_valid[..., None]).sum(1), dim=-1)
    hardness = (F.normalize(pool, dim=-1) * centroid[:, None]).sum(-1)
    # argmax picks the earliest position in a tie, including repeated pool vectors.
    best = hardness.masked_fill(~eligible_decoy, -torch.inf).argmax(-1)
    alternatives = torch.stack((target[selected, 0], pool[selected, best[selected]]), dim=1)
    return selected, context[selected], context_valid[selected], alternatives


def history_aux_loss(model, batch):
    """Return mean pairwise contrastive loss (FP32) and number of eligible feeds.

    The caller isolates dropout with torch.random.fork_rng. Position 0 is the
    held-out newest history event. Only positions 1..32 enter the shared
    encoder; positions 33..64 provide alternatives. No current user/candidate
    attributes, labels or auxiliary-only parameters are used. Input batches
    expose vectors, not history IDs; duplicate checks apply to exact vectors.
    """
    device = batch["history_embeddings"].device
    with torch.autocast(device.type, enabled=False):
        task = _history_task(batch)
    if task is None:
        return model.item.bias.float().sum() * 0, 0
    rows, context, valid, alternatives = task
    direction, _ = model._vectors(context)
    region = slice(1, CONTEXT_END)
    positions = torch.arange(context.size(1), device=device)
    tokens = (
        model.item(direction)
        + model.category(batch["history_category"][rows, region].masked_fill(~valid, 0))
        + model.event_type(batch["history_type"][rows, region].masked_fill(~valid, 0))
        + model.event_source(batch["history_source"][rows, region].masked_fill(~valid, 0))
        + model.position(positions)[None]
    )
    blank = model.user(context.new_zeros((len(rows), model.embedding_dim)))[:, None]
    sequence = model.input_norm(torch.cat((blank, tokens), dim=1))
    padding = torch.cat((torch.zeros_like(valid[:, :1]), ~valid), dim=1)
    query = model.encoder(sequence, src_key_padding_mask=padding)[:, 0]
    alternative_vectors, _ = model._vectors(alternatives)
    keys = model.item(alternative_vectors)
    with torch.autocast(device.type, enabled=False):
        cosine = (F.normalize(keys.float(), dim=-1) * F.normalize(query.float(), dim=-1)[:, None]).sum(-1)
        loss = F.softplus((cosine[:, 1] - cosine[:, 0]) / TEMPERATURE).mean()
    return loss, len(rows)
