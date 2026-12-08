"""Listwise function matching for a ranker with a candidate-set-dependent forward."""

import torch


def sample_view(valid, generator, fraction=0.75):
    """Select an unlabeled random subset from the real slots of each training feed."""
    if valid.ndim != 2 or valid.dtype != torch.bool or not 0 < fraction <= 1:
        raise ValueError("Expected a 2-D boolean mask and a keep fraction in (0,1]")
    size = valid.sum(1)
    if (size == 0).any():
        raise ValueError("Empty feeds cannot be distilled")
    keep = (fraction * size).ceil().long().clamp(min=1)
    noise = torch.rand(valid.shape, generator=generator, device=valid.device)
    order = noise.masked_fill(~valid, torch.inf).argsort(dim=1)
    chosen = torch.arange(valid.shape[1], device=valid.device)[None] < keep[:, None]
    return torch.zeros_like(valid).scatter_(1, order, chosen)


def click_loss(logits, labels, valid):
    """Full-slate cross-entropy, averaging positives within each informative feed."""
    gold = labels.masked_fill(~valid, 0).float()
    count = gold.sum(1)
    logp = logits.float().masked_fill(~valid, -torch.inf).log_softmax(1).masked_fill(~valid, 0)
    values = -(gold * logp).sum(1) / count.clamp_min(1)
    return values.sum() / (count > 0).sum().clamp_min(1)


def distill_loss(student, teacher, view):
    """Use raw logits aligned by slot; both distributions normalize on the view."""
    if student.shape != teacher.shape or student.shape != view.shape:
        raise ValueError("Student, teacher and view slots must align")
    with torch.no_grad():
        probs = teacher.float().masked_fill(~view, -torch.inf).softmax(1)
    logp = student.float().masked_fill(~view, -torch.inf).log_softmax(1).masked_fill(~view, 0)
    return -(probs * logp).sum(1).mean()
