"""Build a donor-only cold-product vocabulary and encode disjoint histories/slates."""

from pathlib import Path
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from avito_ranker.data.flatten import (
    read_flat,
    read_feeds,
    read_item_embeddings,
    rows_of_feeds,
)
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_native_quant_profile.features import OUT as PROFILE, ROSTER
from ..dec05_teacher_gate.fit import NATIVE
from ..dec05_nested_substitutes.geometry import OUT as LISTS

OUT = PROFILE.parent / "dec05_semantic_denoising"
D = 24
NC = 54
VOC = NC * (D + 1)
H = 96
SEED = 196021


def roster():
    rng = np.random.default_rng(SEED)
    t = read_feeds("train")
    uid = t["user_id"].to_numpy()
    ts = t["timestamp"].to_numpy()
    f = t["feed_id"].to_numpy().astype("i8")
    hist = t["H"].to_numpy()
    with np.load(LISTS / "source-meta.npz") as data:
        ids, roles, prob = [data[k] for k in ("ids", "role", "random")]
    with np.load(NATIVE / "panel-context-gaps.npz") as p:
        panel = p["roster"]
    assert digest(panel) == ROSTER and len(panel) == 630241
    cutoff = int(np.quantile(ts[ids[roles == 0]], 0.28))
    sup = (roles == 0) & (ts[ids] > cutoff)
    control = roles == 1
    bad = np.unique(
        np.r_[
            uid[ids],
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    bad = bad[bad > 0]
    allowed = panel[
        (ts[panel] <= cutoff)
        & (hist[panel] >= 12)
        & ~np.isin(uid[panel], bad)
        & ~np.isin(panel, ids)
    ]
    ukey = np.where(uid[allowed] > 0, uid[allowed].astype("i8"), -f[allowed] - 1)
    rn = np.lexsort((f[allowed], ts[allowed], ukey))
    allowed = allowed[rn[np.r_[True, np.diff(ukey[rn]) != 0]]]
    donors = np.sort(rng.choice(allowed, min(98304, len(allowed)), replace=False))
    fitids = ids[sup]
    hold = ids[control]
    take = np.flatnonzero(sup | control)
    selected = ids[take]
    assert (
        ts[donors].max() < ts[fitids].min()
        and ts[fitids].max() < ts[hold].min()
        and ts[hold].max() < read_feeds("val")["timestamp"].min()
    )
    assert (
        not np.isin(uid[donors][uid[donors] > 0], bad).any()
        and not np.isin(uid[fitids][uid[fitids] > 0], uid[hold]).any()
    )
    union = np.unique(np.r_[donors, selected])
    assert np.isin(union, panel).all() and len(union) <= len(panel)
    np.savez(
        OUT / "roster.npz",
        donors=donors,
        source=selected,
        fit=roles[take] == 0,
        prob=prob[take],
    )
    return (
        donors,
        selected,
        dict(
            donors=len(donors),
            fit=len(fitids),
            control=len(hold),
            union=len(union),
            cutoff=cutoff,
            roster_sha256=ROSTER,
            panel=len(panel),
            source_union_sha256=digest(union.astype("i8")),
            donors_sha256=digest(donors.astype("i8")),
            fit_sha256=digest(fitids.astype("i8")),
            control_sha256=digest(hold.astype("i8")),
            buyer_overlap=0,
        ),
    )


def vocab(t, donors):
    rng = np.random.default_rng(SEED)
    o = t["hist_off"].to_numpy()[donors]
    h = np.minimum(t["H"].to_numpy()[donors], H)
    rr = np.concatenate([o + rng.integers(h) for _ in range(3)])
    ci = read_flat("train", "hist_emb_idx")[rr]
    cats = read_flat("train", "hist_category_id")[rr]
    rr = ci >= 0
    ci = ci[rr]
    cats = cats[rr]
    emb = read_item_embeddings("train")
    vec = emb[ci].astype("f4")
    vec /= np.linalg.norm(vec, axis=1, keepdims=True).clip(1e-8)
    book = np.zeros((NC, D, 128), "f4")
    for c in np.unique(cats):
        x = vec[cats == c]
        if len(x) >= 2 * D:
            book[c] = (
                MiniBatchKMeans(
                    n_clusters=D,
                    n_init=1,
                    max_iter=20,
                    random_state=SEED,
                    batch_size=2048,
                )
                .fit(x)
                .cluster_centers_
            )
    np.save(OUT / "codebook.npy", book)
    return book


def assign(emb, ext, cat, book):
    values = cat.astype("i2") * (D + 1) + D
    for c in np.unique(cat):
        sel = np.flatnonzero((cat == c) & (ext >= 0))
        mu = book[c]
        if len(sel) and np.any(mu):
            v = emb[ext[sel]].astype("f4")
            v /= np.linalg.norm(v, axis=1, keepdims=True).clip(1e-8)
            values[sel] = int(c) * (D + 1) + (v @ mu.T - 0.5 * (mu * mu).sum(1)).argmax(
                1
            )
    return values


def encode(s, tag, tab, book, include_candidates):
    hist = np.minimum(tab["H"].to_numpy(), H)
    ho = tab["hist_off"].to_numpy()
    co = tab["cand_off"].to_numpy()
    n = tab["M"].to_numpy().astype("i8")
    off = n.cumsum() - n
    ei, cat, item, et, es = [
        read_flat(s, nm)
        for nm in [
            "hist_emb_idx",
            "hist_category_id",
            "hist_item_id",
            "hist_event_type",
            "hist_event_source",
        ]
    ]
    emb = read_item_embeddings(s)
    hcode = np.full((len(n), H), -1, "i2")
    hi = np.full((len(n), H), -1, "i4")
    open_feed = np.zeros((len(n), H), bool)
    if include_candidates:
        cc = read_flat(s, "cand_category_id")
        ce = read_flat(s, "cand_emb_idx")
        cand = np.empty(n.sum(), "i2")
    for i in range(0, len(n), 256):
        q = np.arange(i, min(len(n), i + 256))
        lengths = hist[q]
        g = np.repeat(np.arange(len(q)), lengths)
        slot = np.arange(len(g)) - (lengths.cumsum() - lengths)[g]
        rh = rows_of_feeds(ho[q], lengths)
        cats = cat[rh]
        hcode[q[g], slot] = assign(emb, ei[rh], cats, book)
        hi[q[g], slot] = item[rh]
        open_feed[q[g], slot] = (et[rh] == 1) & (es[rh] == 1)
        if include_candidates:
            rr = rows_of_feeds(co[q], n[q])
            cand[off[i] : off[i] + len(rr)] = assign(emb, ce[rr], cc[rr], book)
        if i % 32768 == 0:
            print("encoding", tag, i, len(n), flush=True)
    np.savez(OUT / f"{tag}-history.npz", code=hcode, item=hi, open=open_feed)
    if include_candidates:
        np.save(OUT / f"{tag}-code.npy", cand)
    return dict(
        feeds=len(n),
        history_events=int(hist.sum()),
        candidate_rows=int(n.sum()) if include_candidates else 0,
    )


def run():
    if (OUT / "corpus.json").exists():
        return
    donors, ids, rep = roster()
    t = read_feeds("train")
    print("roster", rep, flush=True)
    book = vocab(t, donors)
    rep["codebook_sha256"] = digest(book)
    rep["K"] = D
    rep["V"] = VOC
    rep["encoded"] = {}
    for s, tag, tab, w in [
        ("train", "donors", t[donors], False),
        ("train", "source", t[ids], True),
        ("val", "val", read_feeds("val"), True),
        ("test", "test", read_feeds("test"), True),
    ]:
        rep["encoded"][tag] = encode(s, tag, tab, book, w)
    for p in (OUT / "corpus.json", Path(__file__).with_name("corpus.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
