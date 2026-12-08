"""Additional placebo matching each endpoint's causal count of feed appearances in the calibration source."""

import json
from pathlib import Path
import numpy as np
from avito_ranker.data.flatten import (
    read_flat,
    read_feeds,
    read_item_embeddings,
    rows_of_feeds,
)
from ..dec04_readout.ridge import score
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_trajectory.evaluate import split_data
from ..dec05_student_stale_category.infer import OUT as ANCHOR
from ..fdx_pilot import blend
from .geometry import OUT, PROFILE, permutation, SEED
from .fit import load_edges, apply, objective


def frequency(s, meta, used):
    n = meta["M"].to_numpy().astype("i8")
    r = rows_of_feeds(meta["cand_off"].to_numpy(), n)
    item = read_flat(s, "cand_item_id")[r]
    if s == "train":
        role = used
        catalog, ix = np.unique(item, return_inverse=True)
        counts = np.zeros(len(catalog), "i4")
        g = np.repeat(np.arange(len(n)), n)
        blocks = meta["timestamp"].to_numpy().astype("i8") // 14400
        sort = np.argsort(blocks[g], kind="stable")
        _, begin = np.unique(blocks[g][sort], return_index=True)
        freq = np.zeros(len(item), "i1")
        for lo, hi in zip(begin, np.r_[begin[1:], len(item)]):
            rr = sort[lo:hi]
            freq[rr] = np.digitize(counts[ix[rr]], [1, 2, 5])
            np.add.at(counts, ix[rr[role[g[rr]] == 0]], 1)
        return freq, item, (catalog, counts, int(blocks[role == 0].max()))
    catalog, counts, last = used
    assert last < np.min(meta["timestamp"].to_numpy().astype("i8") // 14400)
    ix = np.searchsorted(catalog, item).clip(0, len(catalog) - 1)
    found = catalog[ix] == item
    return (
        np.digitize(np.where(found, counts[ix], 0), [1, 2, 5]).astype("i1"),
        item,
        used,
    )


def remap(s, tab, base, e, freq, item):
    rng = np.random.default_rng(SEED)
    n = tab["M"].to_numpy().astype("i8")
    o = n.cumsum() - n
    rr = rows_of_feeds(tab["cand_off"].to_numpy(), n)
    cat = read_flat(s, "cand_category_id")[rr]
    ei = read_flat(s, "cand_emb_idx")[rr]
    emb = read_item_embeddings(s)
    pair_count = np.bincount(e["group"], minlength=len(n))
    pair_off = pair_count.cumsum() - pair_count
    sim_sum = 0
    for i, offset in enumerate(o):
        sl = slice(offset, offset + n[i])
        k = pair_count[i]
        es = slice(pair_off[i], pair_off[i] + k)
        ci = ei[sl]
        vec = emb[ci.clip(0)].astype("f4")
        norm = np.linalg.norm(vec, axis=1)
        good = (ci >= 0) & (norm > 0)
        perm, cell = permutation(cat[sl], item[sl], good, base[sl], rng, freq[sl])
        a, b = e["left"][es] - offset, e["right"][es] - offset
        c, d = perm[a], perm[b]
        if k:
            assert np.array_equal(cell[a], cell[c]) and np.array_equal(cell[b], cell[d])
            sim_sum += np.sum(
                np.einsum("nd,nd->n", vec[c], vec[d]) / (norm[c] * norm[d])
            )
        e["sham_left"][es] = c + offset
        e["sham_right"][es] = d + offset
    aa, bb = e["left"], e["right"]
    cc, dd = e["sham_left"], e["sham_right"]
    changed = ~(((aa == cc) & (bb == dd)) | ((aa == dd) & (bb == cc)))
    return dict(
        mean_sham_cos=float(sim_sum / len(aa)),
        changed=float(changed.mean()),
        freq_cell_counts=np.bincount(freq, minlength=4).tolist(),
        pairs=len(aa),
    )


def run():
    if (OUT / "frequency.json").exists():
        return
    rec = json.loads((OUT / "results.json").read_text())
    params = rec["params"].copy()
    reps = {}
    with np.load(OUT / "source-meta.npz") as data:
        ids, role, random = [data[k] for k in ("ids", "role", "random")]
    src = read_feeds("train")[ids]
    ns = src["M"].to_numpy().astype("i8")
    ob = np.load(OUT / "source-base.npy")
    pos = np.load(OUT / "source-pos.npy")
    e = load_edges("source")
    freq, items, catalog = frequency("train", src, role)
    y = read_flat("train", "cand_target")[rows_of_feeds(src["cand_off"].to_numpy(), ns)]
    reps["source_geometry"] = remap("train", src, ob, e, freq, items)
    par = objective(ob, pos, y, ns, e, role, random, True)
    params["shuffled"] = par["theta"]
    reps["params"] = params
    reps["sham_fit"] = par
    v, g, lab, t, keys, ws, _ = split_data()
    truth = lab["target"].to_numpy()
    f = v["feed_id"].to_numpy()
    u = v["user_id"].to_numpy()
    h = role == 1
    us = src["user_id"].to_numpy()[h]
    fs = src["feed_id"].to_numpy()[h]
    vols = {
        k: score(ns, y, apply(ob, e, params, k))[h]
        for k in ("raw", "geometry", "shuffled", "shuffled_refit")
    }
    reps["source_hold"] = {
        k: dict(
            ndcg=float(val.mean()), true_minus=blend.pair(vols["geometry"], val, us, fs)
        )
        for k, val in vols.items()
    }
    for tag, tab in [("val", v), ("test", t)]:
        n = tab["M"].to_numpy().astype("i8")
        base = np.load(PROFILE / f"native-{tag}.npy")
        e = load_edges(tag)
        freq, item, _ = frequency(tag, tab, catalog)
        reps[tag + "_geometry"] = remap(tag, tab, base, e, freq, item)
        for stage in ("oof", "temporal") if tag == "val" else ("test",):
            anchor = np.load(ANCHOR / f"stochastic-skip-{stage}.npy")
            modes = {"native": base, "direct": anchor}
            reps[stage] = {}
            if stage == "test":
                continue
            mask = ws["all" if stage == "oof" else "late"]
            for name, b in modes.items():
                values = {}
                nd = {}
                for key in ("geometry", "shuffled", "shuffled_refit"):
                    p = apply(b, e, params, key)
                    x, _ = scores.official_report(lab, p, v, g, {"wave": mask})
                    nd[key] = score(n, truth, p)[mask]
                    np.testing.assert_allclose(
                        x["wave"], nd[key].mean(), atol=2e-10, rtol=0
                    )
                    values[key] = x["wave"]
                reps[stage][name] = dict(
                    ndcg=values,
                    paired={
                        k: blend.pair(nd["geometry"], nd[k], u[mask], f[mask])
                        for k in ("shuffled", "shuffled_refit")
                    },
                )
    for p in (OUT / "frequency.json", Path(__file__).with_name("frequency.json")):
        json_out(p, reps)


if __name__ == "__main__":
    run()
