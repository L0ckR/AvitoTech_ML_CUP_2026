"""Match confirmed historical opens to the earlier slate that actually offered them."""

import hashlib
import json

import numpy as np
from avito_ranker.data.flatten import read_feeds, read_flat, read_item_embeddings

from ..dec04_ensemble.mixer import HOST

OUT = HOST / "dec05_open_geometry"
SEED = 512051
H = 32
GAP = 2
NEG = 7


def arrays(split):
    t = read_feeds(split)
    f = {
        key: t[key].to_numpy()
        for key in ("cand_off", "M", "hist_off", "H", "user_id", "timestamp")
    }
    f.update(
        {
            k: read_flat(split, k)
            for k in (
                "cand_item_id",
                "cand_emb_idx",
                "cand_category_id",
                "hist_item_id",
                "hist_emb_idx",
                "hist_category_id",
                "hist_event_type",
                "hist_event_source",
            )
        }
    )
    return f


def unit(x):
    a = x.astype("f4")
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-6)


def contexts(f, bank, i, categories):
    start = int(f["hist_off"][i])
    end = start + min(int(f["H"][i]), GAP + H)
    rr = np.arange(start + GAP, end)
    hx = f["hist_emb_idx"][rr]
    good = hx >= 0
    rr = rr[good]
    h = unit(bank[hx[good]])
    # Prefer earlier confirmed source-1 opens, while retaining other pre-request context.
    w = np.exp2(-(rr - start - GAP) / 12.0).astype("f4") * np.where(
        (f["hist_event_type"][rr] == 1) & (f["hist_event_source"][rr] == 1), 1.0, 0.25
    ).astype("f4")
    wcat = (
        np.equal(f["hist_category_id"][rr, None], categories[None, :]).astype("f4")
        * w[:, None]
    )
    global_q = unit(w @ h)
    cat_q = unit(wcat.T @ h)
    return np.column_stack([np.tile(global_q, (len(categories), 1)), cat_q]).astype(
        "f4"
    )


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(SEED)
    f = arrays("train")
    bank = read_item_embeddings("train")
    y = read_flat("train", "cand_target")
    with np.load(HOST / "dec05_delayed/labels.npz") as prev:
        old, new, prefix = [prev[k] for k in ("ids", "later", "prefix")]
    with np.load(HOST / "dec04_native/panel-density160.npz") as dp:
        common = dp["roster"]
    banned = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    banned = banned[banned > 0]
    assert (
        np.isin(old, common).all()
        and np.isin(new, common).all()
        and not np.isin(f["user_id"][old], banned).any()
        and np.array_equal(f["user_id"][old], f["user_id"][new])
    )
    assert (f["timestamp"][new] > f["timestamp"][old]).all()
    used_users = set()
    pairs = []
    for k in rng.permutation(len(old)):
        u = int(f["user_id"][old[k]])
        if u > 0 and u not in used_users:
            pairs.append(k)
            used_users.add(u)
            if len(pairs) == 12288:
                break
    pairs = np.array(sorted(pairs))
    assert len(np.unique(np.r_[old[pairs], new[pairs]])) == 2 * len(pairs) <= 24576
    print("matched disjoint common20 train snapshots", len(pairs) * 2, flush=True)
    source = []
    query = []
    cands = []
    cats = []
    buyers = []
    modes = []
    pos_item = []
    pos_idx = []
    witness = []
    clicklab = []
    for k in pairs:
        i, j = int(old[k]), int(new[k])
        start = int(f["cand_off"][i])
        m = int(f["M"][i])
        r = np.arange(start, start + m)
        hs = int(f["hist_off"][i])
        he = hs + int(f["H"][i])
        prior = np.unique(f["hist_item_id"][hs:he])
        lo = int(f["hist_off"][j])
        hi = lo + int(prefix[k])
        rr = np.arange(lo, hi)
        seen = f["hist_item_id"][rr]
        opens = np.unique(
            seen[(f["hist_event_type"][rr] == 1) & (f["hist_event_source"][rr] == 1)]
        )
        ci = f["cand_item_id"][r]
        cc = f["cand_category_id"][r]
        ix = f["cand_emb_idx"][r]
        labels = y[r] > 0
        openmask = np.isin(ci, opens) & ~np.isin(ci, prior) & (ci > 0)
        valid = ix >= 0
        available = np.unique(cc[valid & (labels | openmask)])
        q = contexts(f, bank, i, available)
        for mode, targets in (("click", labels), ("open", openmask)):
            for category, vec in zip(available, q, strict=True):
                positives = np.flatnonzero(targets & valid & (cc == category))
                neg = np.flatnonzero(
                    ~labels & ~np.isin(ci, seen) & valid & (cc == category) & (ci > 0)
                )
                if not len(positives) or len(neg) < NEG or not np.any(vec):
                    continue
                # Preserve all certified distinct positives, up to three in the same source slate/category.
                for z in rng.permutation(positives)[:3]:
                    nr = rng.choice(neg, size=NEG, replace=False)
                    source.append(i)
                    witness.append(j)
                    query.append(vec)
                    cats.append(category)
                    buyers.append(f["user_id"][i])
                    modes.append(mode == "open")
                    cands.append(ix[np.r_[z, nr]])
                    pos_item.append(ci[z])
                    pos_idx.append(ix[z])
                    clicklab.append(labels[z])
    cands = np.asarray(cands)
    kind = np.asarray(modes)
    category = np.asarray(cats)
    buyer = np.asarray(buyers)
    item = np.asarray(pos_item)
    ei = np.asarray(pos_idx)
    donor = np.arange(len(cands))
    keep = np.ones(len(cands), bool)
    cutoff = float(np.quantile(f["timestamp"][old[pairs]], 0.80))
    fit_end = f["timestamp"][np.asarray(witness)] < cutoff
    held = f["timestamp"][np.asarray(source)] >= cutoff
    part = np.where(fit_end, 0, np.where(held, 1, -1))
    keep = part >= 0
    for stage in (0, 1):
        for c in np.unique(category[kind & (part == stage)]):
            mask = np.flatnonzero(kind & (category == c) & (part == stage))
            ordered = rng.permutation(mask)
            if len(ordered) < 2:
                keep[ordered] = False
                continue
            partner = np.roll(ordered, 1)
            donor[ordered] = partner
            collisions = (
                (buyer[ordered] == buyer[partner])
                | (item[ordered] == item[partner])
                | (cands[ordered, 1:] == ei[partner, None]).any(1)
            )
            keep[ordered[collisions]] = False
    assert np.array_equal(part[keep], part[donor[keep]])
    kind = kind[keep]
    ix = cands[keep]
    donor_idx = ei[donor[keep]]
    assert (ix[kind, 0] != donor_idx[kind]).all() and np.all(
        ix[kind, 1:] != donor_idx[kind, None]
    )
    assert np.array_equal(category[keep][kind], category[donor[keep]][kind])
    np.savez(
        OUT / "train.npz",
        query=np.asarray(query, dtype="f2")[keep],
        choices=bank[ix],
        perm_positive=bank[donor_idx],
        partition=part[keep],
        source=np.asarray(source)[keep],
        witness=np.asarray(witness)[keep],
        buyer=buyer[keep],
        kind=kind,
        category=category[keep],
        clicked=np.asarray(clicklab)[keep],
    )
    info = {
        "source_snapshots": int(len(pairs) * 2),
        "distinct_buyers": len(pairs),
        "known_eval_buyer_overlap": 0,
        "budget_common20": 630241,
        "actual_feeds_supplied_examples": len(np.unique(np.asarray(source)[keep])),
        "click_choices": int((~kind).sum()),
        "historical_open_choices": int(kind.sum()),
        "open_positive_fraction_confirmed_click": float(
            np.mean(np.asarray(clicklab)[keep][kind])
        ),
        "skipped_shuffle_collisions": int(((~keep) & (part >= 0)).sum()),
        "cutoff_timestamp": cutoff,
        "split_crossing_rows": int((part < 0).sum()),
        "negatives_per_choice": NEG,
        "history_event_gap": GAP,
        "max_prior_events": H,
        "source_pair_sha256": hashlib.sha256(
            np.column_stack([old[pairs], new[pairs]]).astype("<i8").tobytes()
        ).hexdigest(),
    }
    (OUT / "data.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    prepare()
