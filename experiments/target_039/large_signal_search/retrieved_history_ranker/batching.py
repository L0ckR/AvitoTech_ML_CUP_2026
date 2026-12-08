"""Length-bucketed full slates bounded by device working memory."""
from ..sequential_transducer.batches import batches as length_batches

PAD_LIMIT = 14_000


def split_padded(sizes, ids, max_batch, slot_limit=PAD_LIMIT):
    """Preserve the real rows and their order, bounding n * max(length)."""
    if max_batch <= 0 or slot_limit <= 0:
        raise ValueError("Positive microbatch and slot limit required")
    start, width = 0, 0
    for j, example in enumerate(ids):
        value = int(sizes[example])
        if not 1 <= value <= slot_limit:
            raise ValueError(f"Complete slate needs {value} slots, limit {slot_limit}")
        trial = max(value, width)
        if (j-start+1)*trial > slot_limit or j-start == max_batch:
            yield ids[start:j]
            start, width = j, value
        else:
            width = trial
    if start < len(ids):
        yield ids[start:]


def budgeted_batches(shard, ids, max_batch, rng, shuffle):
    """Apply both the feed count and the padded candidate slot budget."""
    for batch in length_batches(shard, ids, max_batch, rng, shuffle):
        yield from split_padded(shard.size, batch, max_batch)
