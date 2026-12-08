"""Find eligible neighbors from earlier time blocks and transfer their preconditioned ranking gradients."""

from pathlib import Path
import numpy as np
from .. import validation
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_gradient.select import buyer_fold
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .bank import OUT, SEED, unit

K = 48
TRUST = 0.20
TEMPERATURE = 0.15
PRIOR = 48.0
ARM = ("global", "shuffled", "local")
WINDOW = 14400


def load(tag):
    with np.load(OUT / f"{tag}-feeds.npz") as f:
        return {k: f[k] for k in f.files}


def strata(b):
    return 2 * (b["user"] > 0) + (b["n"] >= 80)


def unique_users(bank, ids):
    user = bank["user"][ids]
    feed = bank["feed"][ids].astype("i8")
    key = np.where(user > 0, user, -1 - feed)
    a = np.lexsort((feed, -bank["ts"][ids].astype("i8"), key))
    return np.sort(ids[a[np.r_[True, np.diff(key[a]) != 0]]]) if len(a) else ids


def permute(bank, ids):
    length = np.digitize(bank["n"][ids], [32, 80, 160])
    history = np.digitize(bank["h"][ids], [8, 64, 200])
    click = np.digitize(bank["clicks"][ids], [2, 4])
    cells = (
        (
            (bank["ts"][ids].astype("i8") // WINDOW * 2 + (bank["user"][ids] > 0)) * 4
            + length
        )
        * 4
        + history
    ) * 3 + click
    rng = np.random.default_rng(SEED + 31)
    key = rng.random(len(ids))
    order = np.lexsort((bank["feed"][ids], key, cells))
    bins, count = np.unique(cells[order], return_counts=True)
    lo = count.cumsum() - count
    first = np.repeat(lo, count)
    nc = np.repeat(count, count)
    shift = np.repeat([int(rng.integers(1, m)) if m > 1 else 0 for m in count], count)
    p = np.empty(len(ids), "i4")
    p[order] = order[first + (np.arange(len(ids)) - first + shift) % nc]
    np.testing.assert_array_equal(np.sort(p), np.arange(len(ids)))
    np.testing.assert_array_equal(cells[p], cells)
    return p


def local_estimates(source, donors, query, qids):
    donor = unique_users(source, donors[source["clicks"][donors] > 0])
    D = source["grad"].shape[1]
    result = {k: np.zeros((len(qids), D), "f4") for k in ARM}
    support = np.zeros(len(qids), bool)
    diag = np.zeros((len(qids), 3), "f4")
    if not len(donor):
        return result, support, diag
    # Matched stratum, actual cosine distances and all kernel weights are identical for the two local arms.
    dc = strata(source)[donor]
    qc = strata(query)[qids]
    for code in np.unique(qc):
        di = donor[dc == code]
        qi = np.flatnonzero(qc == code)
        if len(di) < 16:
            continue
        support[qi] = True
        p = permute(source, di)
        true = source["grad"][di]
        sh = true[p]
        glob = true.mean(0)
        dk = source["unitkey"][di]
        kk = min(K, len(di))
        changed = di != di[p]
        assert not np.isin(
            query["user"][qids[qi]][query["user"][qids[qi]] > 0], source["user"][di]
        ).any()
        for start in range(0, len(qi), 128):
            loc = qi[start : start + 128]
            cos = query["unitkey"][qids[loc]] @ dk.T
            nn = np.argpartition(-cos, kk - 1, axis=1)[:, :kk]
            sim = np.take_along_axis(cos, nn, axis=1)
            w = np.exp((sim - sim.max(1, keepdims=True)) / TEMPERATURE)
            w /= w.sum(1, keepdims=True)
            eff = 1 / (w * w).sum(1)
            mix = (eff / (eff + PRIOR))[:, None]
            result["global"][loc] = glob
            result["local"][loc] = (1 - mix) * glob + mix * np.einsum(
                "nk,nkd->nd", w, true[nn]
            )
            result["shuffled"][loc] = (1 - mix) * glob + mix * np.einsum(
                "nk,nkd->nd", w, sh[nn]
            )
            diag[loc] = np.column_stack(
                (
                    (w * sim).sum(1),
                    eff,
                    (w * changed[nn]).sum(1),
                )
            )
    return result, support, diag


def direction(gradient, inv, F):
    vec = gradient @ inv
    norm = np.sqrt(np.einsum("nd,nd->n", vec, vec @ F).clip(0))
    scale = np.minimum(1, TRUST / np.maximum(norm, 1e-8))
    return (scale[:, None] * vec).astype("f4")


def apply(tag, base, vec, n, ids, kind):
    rows = np.load(OUT / f"{tag}-rows.npy", mmap_mode="r")
    offset = n.cumsum() - n
    result = np.empty(n[ids].sum(), "f4")
    dest = 0
    for start in range(0, len(ids), 256):
        take = ids[start : start + 256]
        ns = n[take]
        g = np.repeat(np.arange(len(take)), ns)
        rr = offset[take][g] + np.arange(len(g)) - (ns.cumsum() - ns)[g]
        change = np.einsum(
            "nd,nd->n", rows[rr].astype("f4"), vec[start : start + len(take)][g]
        )
        result[dest : dest + len(g)] = base[rr] + change
        dest += len(g)
    assert np.isfinite(result).all()
    write_array(OUT / f"{kind}-{tag}.npy", result)


def gradient_check(grads, vec, u, feed, g):
    vals = {k: np.einsum("nd,nd->n", grads, v) for k, v in vec.items()}
    rep = {}
    for name, m in g.items():
        d = vals["local"][m] - vals["shuffled"][m]
        rep[name] = {
            **{k: float(v[m].mean()) for k, v in vals.items()},
            "local_minus_shuffled": float(d.mean()),
            "cluster_bootstrap_ci95": blend.bootstrap(d, u[m], feed[m], SEED + 99),
        }
    return rep


def run():
    if (OUT / "transfer.json").exists():
        return
    s, v, t = [load(k) for k in ("source", "val", "test")]
    fit = np.flatnonzero(s["source_fit"])
    hold = np.flatnonzero(~s["source_fit"])
    donor_source = unique_users(s, fit)
    center = s["key"][fit].mean(0)
    for b in (s, v, t):
        b["unitkey"] = unit(b["key"] - center)
    F = np.load(OUT / "fisher.npy")
    ridge = 0.25 * F.trace() / len(F)
    inv = np.linalg.inv(F + ridge * np.eye(len(F))).astype("f4")
    F = F.astype("f4")
    assert (
        s["ts"][fit].max() < s["ts"][hold].min() and s["ts"][hold].max() < v["ts"].min()
    )
    banned = np.unique(np.r_[v["user"][v["ts"] > validation.FIT_END], t["user"]])
    banned = banned[banned > 0]
    target = np.flatnonzero(
        (v["ts"] <= validation.FIT_END) & ~np.isin(v["user"], banned)
    )
    assert len(target) == 7492
    folds = buyer_fold(v["user"], v["feed"], 5)
    rep = dict(
        k=K,
        temperature=TEMPERATURE,
        local_prior_queries=PRIOR,
        fisher_ridge=float(ridge),
        max_fisher_std=TRUST,
        source_donors=len(donor_source),
        early_val_allowed=len(target),
        early_val_ids_sha256=digest(v["feed"][target].astype("<i8")),
        source_first=int(s["ts"][fit].min()),
        source_last=int(s["ts"][fit].max()),
        val_donor_first=int(v["ts"][target].min()),
        val_donor_last=int(v["ts"][target].max()),
        cohorts={},
        gradient_audit={},
        time_window_seconds=WINDOW,
    )
    # Independent forward source test of whether neighbor identity transfers a gradient between buyers.
    a, sup, di = local_estimates(s, donor_source, s, hold)
    dirs = {k: direction(x, inv, F) for k, x in a.items()}
    rep["gradient_audit"]["independent_source"] = gradient_check(
        s["grad"][hold], dirs, s["user"][hold], s["feed"][hold], {"all": sup}
    )
    for k, vec in dirs.items():
        apply("source", np.load(OUT / "source-base.npy"), vec, s["n"], hold, k)
    for mode, q, tag in (
        ("oof", v, "val"),
        ("temporal", v, "val"),
        ("test", t, "test"),
    ):
        qids = np.arange(len(q["n"]))
        qfold = folds if mode == "oof" else np.zeros(len(qids), "i4")
        earlier = q["ts"].astype("i8") // WINDOW * WINDOW
        # The late and test predictions share the original buyer-purged cutoff. For other val queries,
        # even the forward diagnostic only sees strictly preceding blocks and other known buyers.
        horizon = np.minimum(earlier, validation.FIT_END + 1)
        sets = np.column_stack((qfold, horizon))
        uc, ix = np.unique(sets, axis=0, return_inverse=True)
        directions = {k: np.zeros((len(qids), len(F)), "f4") for k in ARM}
        covered = np.zeros(len(qids), bool)
        diagnostic = np.zeros((len(qids), 6), "f4")
        budgets = []
        sa, savail, sd = local_estimates(s, donor_source, q, qids)
        if mode == "oof":
            source_directions = {k: direction(x, inv, F) for k, x in sa.items()}
            rep["gradient_audit"]["source_to_val"] = gradient_check(
                v["grad"],
                source_directions,
                v["user"],
                v["feed"],
                {"all": savail, "late": savail & (v["ts"] > validation.TUNE_END)},
            )
            for k, vec in source_directions.items():
                apply(
                    "val",
                    np.load(OUT / "val-base.npy"),
                    vec,
                    v["n"],
                    qids,
                    "from_source_" + k,
                )
        for group, (fold, cut) in enumerate(uc):
            held_ids = np.flatnonzero(ix == group)
            permitted = target[v["ts"][target] < cut]
            if mode == "oof":
                permitted = permitted[folds[permitted] != fold]
            else:
                bad = q["user"][held_ids]
                permitted = permitted[~np.isin(v["user"][permitted], bad[bad > 0])]
            tv, valid, td = local_estimates(v, permitted, q, held_ids)
            valid &= savail[held_ids]
            covered[held_ids] = valid
            diagnostic[held_ids] = np.column_stack((sd[held_ids], td))
            if len(permitted):
                assert v["ts"][permitted].max() < q["ts"][held_ids].min()
            budgets.append(
                dict(
                    queries=len(held_ids),
                    fold=int(fold),
                    latest_exclusive=int(cut),
                    target_label_slates=len(permitted),
                    supported=int(valid.sum()),
                )
            )
            for k in ARM:
                drift = tv[k] - sa[k][held_ids]
                drift[~valid] = 0
                directions[k][held_ids] = direction(drift, inv, F)
        rep["cohorts"][mode] = dict(
            supported=int(covered.sum()),
            queries=len(qids),
            mean_neighbor_similarity_effn_shuffled_share=diagnostic[covered]
            .mean(0)
            .tolist(),
            blocks=budgets,
        )
        if tag == "val":
            masks = dict(all=covered, late=covered & (v["ts"] > validation.TUNE_END))
            rep["gradient_audit"][mode] = gradient_check(
                v["grad"], directions, v["user"], v["feed"], masks
            )
        base = np.load(OUT / f"{tag}-base.npy")
        for k, vec in directions.items():
            apply(tag, base, vec, q["n"], qids, mode + "-" + k)
        print(mode, "available", covered.sum(), "of", len(covered), flush=True)
    for p in (OUT / "transfer.json", Path(__file__).with_name("transfer.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
