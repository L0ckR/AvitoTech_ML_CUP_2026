"""Build disjoint reciprocal pairs and score-rank/category-matched sham nests."""

from pathlib import Path
import numpy as np
from avito_ranker.data.flatten import (
    read_flat,
    read_feeds,
    read_item_embeddings,
    rows_of_feeds,
)
from ..dec04_readout.ridge import zscore
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_native_quant_profile.features import OUT as PROFILE, ROSTER
from ..dec05_teacher_gate.fit import source, NATIVE, NATIVE_IDS
from ..dec05_teacher_gate.offset_pool import exposure
from ..fdx_pilot.train import write_array

OUT = PROFILE.parent / "dec05_nested_substitutes"
SEED = 37817
CUTS = (0.65, 0.85)
BANDS = (5, 15, 40)


def permutation(category, slots, good, score, rng, freq=None):
    n = len(category)
    row = np.arange(n)
    # Shuffle embedding identities in a bijection, conditional on slate, category, score rank and observed embedding.
    rank = np.empty(n, "i4")
    rank[np.lexsort((slots, -score))] = row
    rankbin = np.digitize(rank, BANDS)
    code = category.astype("i8") * (len(BANDS) + 1) * 2 + rankbin * 2 + good
    if freq is not None:
        code = code * 4 + freq
    order = np.lexsort((rng.random(n), code))
    starts = np.r_[True, np.diff(code[order]) != 0]
    first = np.maximum.accumulate(np.where(starts, row, 0))
    last = np.r_[starts[1:], True]
    k = row + 1
    k[last] = first[last]
    perm = np.empty(n, "i4")
    perm[order] = order[k]
    return perm, code


def edges(x, category, slots, good, score, rng):
    n = len(x)
    sim = x @ x.T
    valid = (
        (category[:, None] == category)
        & good[:, None]
        & good
        & (category[:, None] > 0)
        & (slots[:, None] != slots)
    )
    sim[~valid] = -2.0
    near = sim.argmax(1)
    row = np.arange(n)
    sim_best = sim[row, near]
    a = np.flatnonzero((row < near) & (near[near] == row) & (sim_best >= CUTS[0]))
    b = near[a]
    perm, code = permutation(category, slots, good, score, rng)
    c, d = perm[a], perm[b]
    assert np.array_equal(code[a], code[c]) and np.array_equal(code[b], code[d])
    return a, b, c, d, sim_best[a], sim[c, d]


def construct(tag, split, tab, ids, base):
    n = tab["M"].to_numpy().astype("i8")
    off = n.cumsum() - n
    raw_off = tab["cand_off"].to_numpy()
    fids = tab["feed_id"].to_numpy()
    emb = read_item_embeddings(split)
    idx = read_flat(split, "cand_emb_idx")
    cat = read_flat(split, "cand_category_id")
    item = read_flat(split, "cand_item_id")
    rng = np.random.default_rng(SEED)
    names = ("left", "right", "sham_left", "sham_right", "cos", "sham_cos", "group")
    out = {k: [] for k in names}
    for i in range(0, len(n), 256):
        feeds = np.arange(i, min(len(n), i + 256))
        ns = n[feeds]
        mini = ns.cumsum() - ns
        rr = rows_of_feeds(raw_off[feeds], ns)
        ci = idx[rr]
        x = emb[ci.clip(0)].astype("f4")
        norm = np.linalg.norm(x, axis=1)
        good = (ci >= 0) & (norm > 0)
        x /= norm.clip(1e-8)[:, None]
        cats = cat[rr]
        items = item[rr]
        for j, o, m in zip(feeds, mini, ns):
            sl = slice(o, o + m)
            ss = slice(off[j], off[j] + m)
            a, b, c, d, r, s = edges(
                x[sl], cats[sl], items[sl], good[sl], base[ss], rng
            )
            if not len(a):
                continue
            for name, val in zip(
                names,
                (
                    off[j] + a,
                    off[j] + b,
                    off[j] + c,
                    off[j] + d,
                    r,
                    s,
                    np.full(len(a), j),
                ),
            ):
                out[name].append(val)
        if i % 16384 == 0:
            print("geometry", tag, i, len(n), flush=True)
    out = {
        k: np.concatenate(v).astype("f4" if k in ("cos", "sham_cos") else "i4")
        for k, v in out.items()
    }
    for a, b in [("left", "right"), ("sham_left", "sham_right")]:
        assert len(np.unique(np.r_[out[a], out[b]])) == 2 * len(out[a])
        assert np.all(np.searchsorted(off, out[a], side="right") - 1 == out["group"])
        assert np.all(np.searchsorted(off, out[b], side="right") - 1 == out["group"])
    np.savez(OUT / f"{tag}-edges.npz", **out)
    return dict(
        feeds=len(n),
        rows=int(n.sum()),
        source_fidx_sha256=digest(ids.astype("i8")),
        feed_id_sha256=digest(fids.astype("i8")),
        pairs=len(out["left"]),
        exposed_separate_feeds=len(np.unique(out["group"])),
        close_pairs=int((out["cos"] >= CUTS[1]).sum()),
        mean_cos=float(out["cos"].mean()),
        mean_sham_cos=float(out["sham_cos"].mean()),
        fraction_pairs_changed=float(
            (
                ~(
                    (
                        (out["left"] == out["sham_left"])
                        & (out["right"] == out["sham_right"])
                    )
                    | (
                        (out["left"] == out["sham_right"])
                        & (out["right"] == out["sham_left"])
                    )
                )
            ).mean()
        ),
    )


def run():
    if (OUT / "geometry.json").exists():
        return
    ta, raw, y, role, pr, canonical = source()
    n = ta["M"].to_numpy().astype("i8")
    off = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    base = np.column_stack([zscore(raw[k], n) for k in NATIVE_IDS]).mean(1)
    del raw
    np.savez(OUT / "source-meta.npz", ids=ta["fidx"].to_numpy(), role=role, random=pr)
    write_array(OUT / "source-base.npy", base)
    write_array(OUT / "source-pos.npy", exposure(ta, role, pr, n, off, g).astype("f4"))
    uid = ta["user_id"].to_numpy()
    future = np.r_[
        read_feeds("val")["user_id"].to_numpy(),
        read_feeds("test")["user_id"].to_numpy(),
    ]
    assert (
        not np.isin(uid[uid > 0], future[future > 0]).any()
        and not np.isin(
            uid[(role == 0) & (uid > 0)], uid[(role == 1) & (uid > 0)]
        ).any()
    )
    assert (
        ta["timestamp"].to_numpy()[role == 0].max()
        < ta["timestamp"].to_numpy()[role == 1].min()
    )
    with np.load(NATIVE / "panel-context-gaps.npz") as p:
        assert (
            digest(p["roster"]) == ROSTER
            and np.isin(ta["fidx"].to_numpy(), p["roster"]).all()
        )
    np.testing.assert_array_equal(
        y,
        read_flat("train", "cand_target")[rows_of_feeds(ta["cand_off"].to_numpy(), n)],
    )
    rep = dict(
        cosine_cuts=CUTS,
        rank_cuts=BANDS,
        seed=SEED,
        eligible_source_roster=630241,
        roster_sha256=ROSTER,
        withheld_native_buyers=True,
        disjoint_eval_known_buyers=True,
        roles=canonical["split"],
        splits={},
    )
    rep["splits"]["source"] = construct(
        "source", "train", ta, ta["fidx"].to_numpy(), base
    )
    for s in ("val", "test"):
        t = read_feeds(s)
        rep["splits"][s] = construct(
            s, s, t, np.arange(len(t)), np.load(PROFILE / f"native-{s}.npy")
        )
    for p in (OUT / "geometry.json", Path(__file__).with_name("geometry.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
