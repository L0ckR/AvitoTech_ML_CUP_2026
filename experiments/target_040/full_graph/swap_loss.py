"""Mix click cross-entropy with logistic comparisons weighted by their full-list NDCG swap."""
from contextlib import contextmanager
from unittest.mock import patch

import torch
from torch.nn.functional import softplus
from avito_ranker.training import finetune as upstream


def loss(scores, targets, mask):
    scores=scores.float().masked_fill(~mask,-1e4)
    positive=(targets>0)&mask
    negative=mask&~positive
    clicks=positive.sum(1)
    cross_entropy=-(scores.log_softmax(1)*positive).sum(1)/clicks.clamp_min(1)
    row,col=torch.where(positive)
    with torch.no_grad():
        # Stable ordering puts negatives first if two real scores are equal.
        by_label=positive.long().argsort(dim=1,stable=True)
        sortable=scores.masked_fill(~mask,-torch.inf).gather(1,by_label)
        order=by_label.gather(1,sortable.argsort(dim=1,descending=True,stable=True))
        rank=order.argsort(1)
        discount=1/torch.log2(rank+2.)
        weight=(discount[row,col,None]-discount[row]).abs()*negative[row]
        # Within one feed IDCG is a common factor and cancels when the swap mass is normalized.
        total=scores.new_zeros(len(scores)).index_add_(0,row,weight.sum(1))
    difference=scores[row,col,None]-scores[row]
    pair=scores.new_zeros(len(scores)).index_add_(0,row,(weight*softplus(-difference)).sum(1))
    pair=torch.where(total>0,pair/total.clamp_min(1e-12),cross_entropy)
    return (.5*(cross_entropy+pair)).sum()/(clicks>0).sum().clamp_min(1)


@contextmanager
def objective(use_swaps):
    if use_swaps:
        with patch.object(upstream,"mean_listwise_loss",loss):
            yield
    else:
        yield
