"""Row reductions over the released sampled-softmax logits, including duplicate targets."""
import torch
import triton
import triton.language as tl


@triton.jit
def _stats(SCALED, POS, LOGQ, BIAS, TARGET, POOL, NORMALIZER, BEATEN, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < K
    scaled = tl.load(SCALED + row * K + col, mask=valid, other=0).to(tl.float32)
    prior = tl.load(LOGQ + col, mask=valid, other=0)
    bias = tl.load(BIAS + col, mask=valid, other=0)
    target = tl.load(TARGET + row)
    same = tl.load(POOL + col, mask=valid, other=-1) == target
    logits = tl.where(valid, tl.where(same, -1.e4, scaled - prior + bias), -float("inf"))
    positive = tl.load(POS + row)
    maximum = tl.maximum(positive, tl.max(logits, axis=0))
    denominator = tl.sum(tl.exp(logits - maximum), axis=0) + tl.exp(positive - maximum)
    tl.store(NORMALIZER + row, maximum + tl.log(denominator))
    tl.store(BEATEN + row, tl.sum((valid & (positive > logits)).to(tl.int32), axis=0) / K)


@triton.jit
def _weights(SCALED, LOGQ, BIAS, TARGET, POOL, NORMALIZER, UPSTREAM, OUT, K: tl.constexpr,
             BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < K
    scaled = tl.load(SCALED + row * K + col, mask=valid, other=0).to(tl.float32)
    prior = tl.load(LOGQ + col, mask=valid, other=0)
    bias = tl.load(BIAS + col, mask=valid, other=0)
    same = tl.load(POOL + col, mask=valid, other=-1) == tl.load(TARGET + row)
    logits = scaled - prior + bias
    grad = tl.exp(logits - tl.load(NORMALIZER + row)) * tl.load(UPSTREAM)
    tl.store(OUT + row * K + col, tl.where(same, 0., grad), mask=valid)


def statistics(scaled, positive, logq, bias, target, pool):
    rows, count = scaled.shape
    normalizer, beaten = torch.empty_like(positive), torch.empty_like(positive)
    width = triton.next_power_of_2(count)
    _stats[(rows,)](scaled, positive, logq, bias, target, pool, normalizer, beaten, count, width,
                    num_warps=8 if width >= 2048 else 4)
    return normalizer, beaten


def weights(scaled, logq, bias, target, pool, normalizer, upstream):
    rows, count = scaled.shape
    result = torch.empty_like(scaled, dtype=torch.float32)
    width = triton.next_power_of_2(count)
    _weights[(rows,)](scaled, logq, bias, target, pool, normalizer, upstream, result, count, width,
                      num_warps=8 if width >= 2048 else 4)
    return result
