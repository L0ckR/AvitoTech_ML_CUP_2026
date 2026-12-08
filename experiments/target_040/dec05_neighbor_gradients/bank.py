"""ListNet gradient and Fisher of frozen tower interaction features, measured per complete query."""

from pathlib import Path
import numpy as np
from avito_ranker.data.flatten import (
    rows_of_feeds,
    read_flat,
    read_feeds,
    read_item_embeddings,
)
from ..dec04_readout.ridge import zscore
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_native_quant_profile.features import OUT as PROFILE, ROSTER
from ..dec05_teacher_gate.fit import source, NATIVE, NATIVE_IDS
from ..dec05_teacher_gate.offset_pool import exposure
from ..fdx_pilot.train import write_array

OUT = PROFILE.parent / "dec05_neighbor_gradients"
D = 32
SCALE = np.float32(np.sqrt(128))
SEED = 191207


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


def pack(s, t, ids, base, y, pos, cal, tag):
    ids = np.asarray(ids, dtype="i8")
    tab = t[ids]
    n = tab["M"].to_numpy().astype("i8")
    h = tab["H"].to_numpy().astype("i8")
    o = np.r_[0, n.cumsum()]
    co = tab["cand_off"].to_numpy()
    ho = tab["hist_off"].to_numpy()
    U = read_flat(s, "user_emb")
    ci = read_flat(s, "cand_emb_idx")
    hi = read_flat(s, "hist_emb_idx")
    it = read_item_embeddings(s)
    P = np.linalg.qr(np.random.default_rng(SEED).normal(size=(128, D)))[0].astype("f4")
    gradient = np.zeros((len(n), 3 * D), "f4")
    keys = np.zeros((len(n), 5 * D), "f4")
    nclick = np.zeros(len(n), "i4")
    fsum = np.zeros((3 * D, 3 * D), "f8")
    cnt = 0
    fmap = np.lib.format.open_memmap(
        OUT / f"{tag}-rows.partial", mode="w+", dtype="f2", shape=(int(o[-1]), 3 * D)
    )
    for j in range(0, len(n), 128):
        f = np.arange(j, min(len(n), j + 128))
        nr = n[f]
        off = nr.cumsum() - nr
        g = np.repeat(np.arange(len(f)), nr)
        r = rows_of_feeds(co[f], nr)
        sl = slice(o[j], o[j + len(f)])
        iv = unit(it[ci[r].clip(0)].astype("f4"))
        iv[ci[r] < 0] = 0
        user = unit(U[ids[f]].astype("f4"))
        # First 32 history events, with a fixed rank-decay and neutral zero for unavailable vectors.
        m = np.minimum(h[f], 32)
        hh = np.zeros_like(user)
        if m.sum():
            gr = np.repeat(np.arange(len(f)), m)
            index = rows_of_feeds(ho[f], m)
            v = unit(it[hi[index].clip(0)].astype("f4"))
            v[hi[index] < 0] = 0
            age = np.arange(len(gr)) - np.repeat(m.cumsum() - m, m)
            np.add.at(hh, gr, (0.95**age).astype("f4")[:, None] * v)
        hh = unit(hh)
        x = np.column_stack(
            (iv @ P, ((iv * user[g]) * SCALE) @ P, ((iv * hh[g]) * SCALE) @ P)
        ).astype("f2")
        fmap[sl] = x
        x = x.astype("f4")
        z = base[sl].astype("f8")
        score_prob = np.exp(z - np.maximum.reduceat(z, off)[g])
        score_prob /= np.add.reduceat(score_prob, off)[g]
        if pos is not None:
            z = z + pos[sl]
        prob = np.exp(z - np.maximum.reduceat(z, off)[g])
        prob /= np.add.reduceat(prob, off)[g]
        mu = np.add.reduceat(prob[:, None] * x, off, axis=0)
        query_mu = np.add.reduceat(score_prob.astype("f4")[:, None] * x, off, axis=0)
        keys[f] = np.column_stack(
            (
                unit(user @ P),
                0.75 * unit(hh @ P),
                0.75 * unit(query_mu[:, :D]),
                0.5 * unit(query_mu[:, D : 2 * D]),
                0.5 * unit(query_mu[:, 2 * D :]),
            )
        )
        if y is not None:
            k = np.add.reduceat(y[sl].astype("i4"), off)
            nclick[f] = k
            hits = (
                np.add.reduceat(y[sl, None] * x, off, axis=0)
                / np.maximum(k, 1)[:, None]
            )
            gradient[f] = np.where((k > 0)[:, None], hits - mu, 0)
        if cal is not None:
            included = cal[f]
            rows = included[g]
            xw = x[rows] * np.sqrt(prob[rows]).astype("f4")[:, None]
            fsum += xw.T @ xw - mu[included].T @ mu[included]
            cnt += int(included.sum())
        if j % 8192 == 0:
            print(tag, j, len(n), flush=True)
    fmap.flush()
    del fmap
    (OUT / f"{tag}-rows.partial").replace(OUT / f"{tag}-rows.npy")
    assert np.isfinite(gradient).all() and np.isfinite(keys).all()
    np.savez(
        OUT / f"{tag}-feeds.npz",
        n=n,
        h=h,
        ids=ids,
        feed=tab["feed_id"].to_numpy(),
        user=tab["user_id"].to_numpy(),
        ts=tab["timestamp"].to_numpy(),
        grad=gradient,
        key=keys,
        clicks=nclick,
        source_fit=cal if cal is not None else np.zeros(len(n), bool),
    )
    write_array(OUT / f"{tag}-base.npy", base)
    if cnt:
        fisher = (fsum + fsum.T) / (2 * cnt)
        ev = np.linalg.eigvalsh(fisher)
        assert ev.min() > -1e-7
        np.save(OUT / "fisher.npy", fisher)
    return dict(
        feeds=len(n),
        rows=len(base),
        fidx_sha256=digest(ids),
        gradient_abs_mean=float(abs(gradient).mean()),
        key_dimensions=5 * D,
        gradient_dimensions=3 * D,
        fisher_slates=cnt,
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT / "bank.json").exists():
        return
    ta, raw, y, role, pr, canonical = source()
    meta = read_feeds("train")
    n = ta["M"].to_numpy().astype("i8")
    off = n.cumsum() - n
    group = np.repeat(np.arange(len(n)), n)
    ex = exposure(ta, role, pr, n, off, group)
    allids = ta["fidx"].to_numpy()
    known = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    uu = ta["user_id"].to_numpy()
    assert not np.isin(uu[uu > 0], known[known > 0]).any()
    with np.load(NATIVE / "panel-context-gaps.npz") as p:
        assert digest(p["roster"]) == ROSTER and np.isin(allids, p["roster"]).all()
    rng = np.random.default_rng(SEED)
    pick = np.sort(
        np.r_[
            rng.choice(np.flatnonzero(role == 0), 16384, replace=False),
            rng.choice(np.flatnonzero(role == 1), 4096, replace=False),
        ]
    )
    rows = rows_of_feeds(off[pick], n[pick])
    sf = role[pick] == 0
    base = np.column_stack([zscore(raw[k][rows], n[pick]) for k in NATIVE_IDS]).mean(1)
    np.testing.assert_array_equal(
        y[rows],
        read_flat("train", "cand_target")[
            rows_of_feeds(ta["cand_off"].to_numpy()[pick], n[pick])
        ],
    )
    rep = dict(
        roster_sha256=ROSTER,
        roster=630241,
        source_only_fisher=16384,
        source_hold=4096,
        exposure_fit=int((role == 0).sum()),
        unique_source_label_roles=len(ta),
        known_eval_buyer_overlap=0,
        input_seed=SEED,
        source_roles=canonical["split"]["role_feed_id_sha256"],
        splits={},
    )
    rep["splits"]["source"] = pack(
        "train", meta, allids[pick], base, y[rows], ex[rows], sf, "source"
    )
    del ex, base, raw, y, rows, group
    for s in ("val", "test"):
        tab = read_feeds(s)
        ids = np.arange(len(tab))
        base = np.load(PROFILE / f"native-{s}.npy")
        rep["splits"][s] = pack(
            s,
            tab,
            ids,
            base,
            read_flat(s, "cand_target") if s == "val" else None,
            None,
            None,
            s,
        )
    for p in (OUT / "bank.json", Path(__file__).with_name("bank.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
