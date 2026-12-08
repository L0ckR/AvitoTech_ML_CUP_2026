"""Rebuild hidden future targets in raw ID space independently from the compiled sampler."""

import hashlib
from pathlib import Path
import numpy as np
from avito_ranker.data.flatten import read_flat, read_feeds, read_item_embeddings
from ..dec05_e125_packed.panel import json_out
from .corpus import OUT, assign, SEED
from .pretrain import examples


def run():
    p = OUT / "audit.json"
    if p.exists():
        return
    with np.load(OUT / "roster.npz") as z:
        ids = z["donors"]
    with np.load(OUT / "donors-history.npz") as z:
        c, item, op = [z[k] for k in ("code", "item", "open")]
    t = read_feeds("train")[ids]
    rng = np.random.default_rng(SEED + 810)
    chosen = rng.choice(len(ids), 64, replace=False)
    book = np.load(OUT / "codebook.npy")
    emb = read_item_embeddings("train")
    names = [
        "hist_item_id",
        "hist_emb_idx",
        "hist_category_id",
        "hist_event_type",
        "hist_event_source",
        "hist_hpos",
    ]
    item_id, ei, cat, event, source, pos = [read_flat("train", nm) for nm in names]
    x, y, row, w = examples(c[chosen], item[chosen], op[chosen], np.array([0, 24, 48]))
    lookup = {(int(i), int(start)): j for j, (i, start) in enumerate(zip(row, w))}
    tested = 0
    labels = 0
    feed_labels = 0
    for i, local in enumerate(chosen):
        start = int(t["hist_off"][int(local)])
        h = min(96, int(t["H"][int(local)]))
        rr = np.arange(start, start + h)
        np.testing.assert_array_equal(pos[rr], np.arange(h))
        code = assign(emb, ei[rr], cat[rr], book)
        np.testing.assert_array_equal(code, c[local, :h])
        np.testing.assert_array_equal(item_id[rr], item[local, :h])
        opened = (event[rr] == 1) & (source[rr] == 1)
        np.testing.assert_array_equal(opened, op[local, :h])
        for anchor in (0, 24, 48):
            end = anchor + 8
            older = item_id[rr[end : end + 32]].tolist()
            expected = np.full((2, 3), -1, "i2")
            if len(older) >= 4:
                for head in range(2):
                    used = set(older)
                    j = 0
                    for ix in range(end - 1, anchor - 1, -1):
                        goods = int(item_id[rr[ix]])
                        if goods < 0 or goods in used or (head == 1 and not opened[ix]):
                            continue
                        used.add(goods)
                        expected[head, j] = code[ix]
                        j += 1
                        if j == 3:
                            break
            key = (i, anchor)
            if expected[0, 0] < 0:
                assert key not in lookup
                continue
            j = lookup[key]
            np.testing.assert_array_equal(expected, y[j])
            np.testing.assert_array_equal(
                x[j, : len(older)], code[end : end + len(older)]
            )
            tested += 1
            labels += int((expected[0] >= 0).sum())
            feed_labels += int((expected[1] >= 0).sum())
    assert tested > 100 and len(lookup) == tested
    receipt = dict(
        donor_slates=len(chosen),
        raw_arrays=names,
        windows=tested,
        distinct_future_items=labels,
        distinct_feed_opens=feed_labels,
        donor_samples_sha256=hashlib.sha256(chosen.tobytes()).hexdigest(),
    )
    for dest in (p, Path(__file__).with_name(p.name)):
        json_out(dest, receipt)


if __name__ == "__main__":
    run()
