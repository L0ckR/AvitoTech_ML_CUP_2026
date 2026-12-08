import math
import unittest

import torch
from torch.nn.functional import softplus

from .swap_loss import loss


class FullListSwapTests(unittest.TestCase):
    def test_sparse_comparisons_match_direct_values_and_gradients(self):
        examples=[([0.,0.,.5,-1.],[1,0,1,0]), ([.3,-.1],[1,1]), ([.2],[0]), ([.1],[1])]
        scores=torch.full((len(examples),5),8.)
        target=torch.zeros_like(scores)
        mask=torch.zeros_like(scores,dtype=torch.bool)
        for i,(s,t) in enumerate(examples):
            scores[i,:len(s)]=torch.tensor(s)
            target[i,:len(t)]=torch.tensor(t)
            mask[i,:len(s)]=True
        scores.requires_grad_(True)
        reference=scores.detach().clone().requires_grad_(True)
        expected=[]
        for i,(s,t) in enumerate(examples):
            positives=[j for j,v in enumerate(t) if v]
            if not positives:
                continue
            v=reference[i,:len(s)]
            ce=-v.log_softmax(0)[positives].mean()
            order=sorted(range(len(s)),key=lambda j:(-s[j],t[j],j))
            discount=[1/math.log2(2+order.index(j)) for j in range(len(s))]
            pairs=[(abs(discount[p]-discount[n]),softplus(v[n]-v[p]))
                   for p in positives for n,label in enumerate(t) if not label]
            expected.append(.5*(ce+sum(w*l for w,l in pairs)/sum(w for w,_ in pairs)) if pairs else ce)
        slow=torch.stack(expected).mean()
        fast=loss(scores,target,mask)
        torch.testing.assert_close(fast,slow,rtol=1e-6,atol=1e-7)
        slow.backward()
        fast.backward()
        torch.testing.assert_close(scores.grad,reference.grad,rtol=1e-6,atol=1e-7)
