"""Calibrate teacher-specific head-to-head disagreements and convert them to a bounded slate-score correction."""

from itertools import permutations
from pathlib import Path
import numba as nb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from avito_ranker.data.flatten import read_flat, rows_of_feeds
from ..dec04_readout.ridge import score, zscore
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_history_choice.evaluate import teacher_members
from ..dec05_native_quant_profile.features import OUT as PROFILE, ROSTER
from ..dec05_teacher_gate.fit import NATIVE_IDS, NATIVE, source
from ..dec05_teacher_gate.offset_pool import exposure
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array

OUT = PROFILE.parent / "dec05_native_teacher_duels"
K = 32
WIDTH = 27
RIDGE = 0.02
METHODS = ("base", "mean_probability", "shuffled", "true")
BLOCKS = (
    "relative_margin",
    "relative_sign",
    "relative_margin_times_abs_consensus",
    "relative_margin_decisive_vote",
    "relative_sign_top3",
    "relative_margin_same_category",
)


def slate(split, tab, raw):
    n = tab["M"].to_numpy().astype("i8")
    offs = n.cumsum() - n
    rr = rows_of_feeds(tab["cand_off"].to_numpy(), n)
    items = read_flat(split, "cand_item_id")[rr]
    cat = read_flat(split, "cand_category_id")[rr]
    teacher = np.column_stack([zscore(raw[j], n) for j in NATIVE_IDS])
    assert teacher.shape == (len(items), 4) and np.isfinite(teacher).all()
    base = teacher.mean(1)
    group = np.repeat(np.arange(len(n)), n)
    order = np.lexsort((items, -base, group))
    rank = np.arange(len(items)) - offs[group]
    keep = rank < K
    top = np.full((len(n), K), -1, "i4")
    top[group[keep], rank[keep]] = order[keep]
    h = tab["feed_id"].to_numpy().astype("u8") + np.uint64(0x9E3779B97F4A7C15)
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    h ^= h >> np.uint64(31)
    names = np.array(list(permutations(range(4))), "i1")[h % 24]
    return n, teacher, base, cat, top, names


@nb.njit(cache=True)
def design(a, b, same, top3):
    d = a - b
    mu = (d[0] + d[1] + d[2] + d[3]) * 0.25
    v = np.sign(d)
    m = (v[0] + v[1] + v[2] + v[3]) * 0.25
    strong = abs(m) >= 0.25
    spread = min(3.0, d.max() - d.min())
    out = np.empty(WIDTH, np.float32)
    for k in range(4):
        centered = d[k] - mu
        vote = v[k] - m
        out[k] = centered
        out[4 + k] = vote
        out[8 + k] = centered * min(abs(mu), 2.0)
        out[12 + k] = centered * strong
        out[16 + k] = vote * top3
        out[20 + k] = centered * same
    out[24] = m
    out[25] = m * top3
    out[26] = mu * spread
    return out, mu


@nb.njit(cache=True)
def disputed(a, b):
    plus = False
    minus = False
    for k in range(4):
        plus |= a[k] > b[k]
        minus |= a[k] < b[k]
    return plus and minus


@nb.njit(parallel=True, cache=True)
def counts(teacher, top, n, y, use):
    pairs = np.zeros(len(n), "i4")
    ambiguous = np.zeros_like(pairs)
    for f in nb.prange(len(n)):
        m = min(n[f], K)
        for a in range(m):
            i = top[f, a]
            for b in range(a + 1, m):
                j = top[f, b]
                if disputed(teacher[i], teacher[j]):
                    ambiguous[f] += 1
                    if use[f] and y[i] != y[j]:
                        pairs[f] += 1
    return pairs, ambiguous


@nb.njit(parallel=True, cache=True)
def examples(teacher, cat, top, n, y, exam, perms, ptr):
    x = np.empty((ptr[-1], WIDTH), "f4")
    sh = np.empty_like(x)
    base = np.empty(ptr[-1], "f8")
    w = np.empty_like(base)
    for f in nb.prange(len(n)):
        if ptr[f] == ptr[f + 1]:
            continue
        at = ptr[f]
        m = min(n[f], K)
        for a in range(m):
            i = top[f, a]
            for b in range(a + 1, m):
                j = top[f, b]
                if y[i] == y[j] or not disputed(teacher[i], teacher[j]):
                    continue
                lhs = i if y[i] else j
                rhs = j if y[i] else i
                z, mu = design(teacher[lhs], teacher[rhs], cat[lhs] == cat[rhs], a < 3)
                x[at] = z
                for c in range(6):
                    for k in range(4):
                        sh[at, 4 * c + k] = z[4 * c + perms[f, k]]
                sh[at, 24:] = z[24:]
                base[at] = exam[lhs] - exam[rhs] + mu
                w[at] = 1.0 / (ptr[f + 1] - ptr[f])
                at += 1
    return x, sh, base, w


def fit(x, base, w):
    w = w / w.sum()
    x = x.astype("f8")
    rms = np.maximum(np.sqrt(w @ (x * x)), 0.25)
    x /= rms

    def objective(beta):
        logits = base + x @ beta
        loss = w @ np.logaddexp(0.0, -logits) + 0.5 * RIDGE * (beta @ beta)
        grad = x.T @ (w * (expit(logits) - 1)) + RIDGE * beta
        return loss, grad

    opt = minimize(
        objective,
        np.zeros(WIDTH),
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-8, "ftol": 1e-13, "maxiter": 90},
    )
    assert opt.success, opt.message
    return opt.x / rms, dict(
        standardized_beta=opt.x.tolist(),
        column_rms=rms.tolist(),
        coefficients=(opt.x / rms).tolist(),
        loss=opt.fun,
        gradient_inf=float(abs(opt.jac).max()),
        iterations=opt.nit,
    )


@nb.njit(cache=True)
def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-max(-30.0, min(30.0, v))))


@nb.njit(parallel=True, cache=True)
def project(teacher, base, cat, top, n, perms, bc, bt):
    out = np.empty((len(base), 3), "f4")
    out[:, 0] = base
    out[:, 1] = base
    out[:, 2] = base
    events = np.zeros((len(n), 2), "i4")
    for f in nb.prange(len(n)):
        m = min(n[f], K)
        flow = np.zeros((3, K))
        curvature = np.ones(m)
        for a in range(m):
            i = top[f, a]
            for b in range(a + 1, m):
                j = top[f, b]
                mu = float(base[i]) - float(base[j])
                p0 = sigmoid(mu)
                h = p0 * (1.0 - p0)
                curvature[a] += h
                curvature[b] += h
                events[f, 0] += 1
                if not disputed(teacher[i], teacher[j]):
                    continue
                z, _ = design(teacher[i], teacher[j], cat[i] == cat[j], a < 3)
                re = 0.0
                sh = 0.0
                pb = 0.0
                for k in range(4):
                    pb += 0.25 * sigmoid(float(teacher[i, k]) - float(teacher[j, k]))
                for k in range(WIDTH):
                    re += z[k] * bt[k]
                    pidx = 4 * (k // 4) + perms[f, k % 4] if k < 24 else k
                    sh += z[pidx] * bc[k]
                delta = (pb - p0, sigmoid(mu + sh) - p0, sigmoid(mu + re) - p0)
                for k in range(3):
                    flow[k, a] += delta[k]
                    flow[k, b] -= delta[k]
                events[f, 1] += 1
        for a in range(m):
            for k in range(3):
                out[top[f, a], k] += min(1.0, max(-1.0, flow[k, a] / curvature[a]))
    return out, events


def run():
    if (OUT / "fit.json").exists():
        return
    tab, raw, y, role, prob, canonical = source()
    n, m, base, cat, top, perm = slate("train", tab, raw)
    del raw
    ids = tab["fidx"].to_numpy()
    with np.load(NATIVE / "panel-context-gaps.npz") as z:
        assert digest(z["roster"]) == ROSTER and np.isin(ids, z["roster"]).all()
    off = n.cumsum() - n
    g = np.repeat(np.arange(len(n)), n)
    exam = exposure(tab, role, prob, n, off, g)
    cal = role == 0
    held = role == 1
    f = tab["feed_id"].to_numpy()
    u = tab["user_id"].to_numpy()
    assert (
        cal.sum() == 42429
        and held.sum() == 22972
        and not np.isin(u[cal & (u > 0)], u[held & (u > 0)]).any()
    )
    pc, amb = counts(m, top, n, y, cal)
    ptr = np.r_[0, pc.cumsum(dtype="i8")]
    x, sh, initial, w = examples(m, cat, top, n, y, exam, perm, ptr)
    np.testing.assert_allclose(
        np.add.reduceat(w, ptr[:-1][pc > 0]), np.ones((pc > 0).sum())
    )
    rs = np.random.default_rng(413703)
    i = rs.integers(0, len(m), 32)
    j = rs.integers(0, len(m), 32)
    for a, b in zip(i, j):
        left, mu = design(m[a], m[b], cat[a] == cat[b], True)
        right, other = design(m[b], m[a], cat[a] == cat[b], True)
        np.testing.assert_array_equal(left, -right)
        np.testing.assert_allclose(mu, -other, atol=1e-7)
    print(
        "training pairs",
        len(x),
        "participating slates",
        int((pc > 0).sum()),
        flush=True,
    )
    bt, rtrue = fit(x, initial, w)
    bc, rshuf = fit(sh, initial, w)
    del x, sh
    rep = dict(
        roster_sha256=ROSTER,
        source_role_ids=canonical["split"]["role_feed_id_sha256"],
        participants=NATIVE_IDS,
        feature_blocks=BLOCKS,
        ridge=RIDGE,
        top=K,
        budget_per_feed=K * (K - 1) // 2,
        fit_feeds=int(cal.sum()),
        fit_feeds_with_pairs=int((pc > 0).sum()),
        fit_pairs=int(ptr[-1]),
        held_feeds=int(held.sum()),
        source_fidx_sha256=digest(ids.astype("<i8")),
        true=rtrue,
        shuffled=rshuf,
        source_control={},
        source_paired={},
        scopes={},
    )
    for s in ("train", "val", "test"):
        if s != "train":
            from avito_ranker.data.flatten import read_feeds

            tt = read_feeds(s)
            n, m, base, cat, top, perm = slate(s, tt, teacher_members(s))
            np.testing.assert_array_equal(base, np.load(PROFILE / f"native-{s}.npy"))
        pred, edge = project(m, base, cat, top, n, perm, bc, bt)
        potential = np.minimum(n, K) * (np.minimum(n, K) - 1) // 2
        np.testing.assert_array_equal(edge[:, 0], potential)
        assert (
            np.all(edge[:, 1] <= edge[:, 0])
            and np.isfinite(pred).all()
            and np.max(np.abs(pred - base[:, None])) < 1.00001
        )
        if s == "train":
            np.testing.assert_array_equal(amb, edge[:, 1])
        groups = (
            {"fit": cal, "control": held}
            if s == "train"
            else {s: np.ones(len(n), bool)}
        )
        for name, ids in groups.items():
            rep["scopes"][name] = dict(
                feeds=int(ids.sum()),
                candidates=int(n[ids].sum()),
                possible=int(edge[ids, 0].sum()),
                disputed=int(edge[ids, 1].sum()),
                feeds_with_disputes=int((edge[ids, 1] > 0).sum()),
                max_pairs=int(edge[ids, 0].max()),
            )
        vls = {"base": base, **{name: pred[:, j] for j, name in enumerate(METHODS[1:])}}
        if s == "train":
            ph = {}
            h = held[g]
            cl = {
                "all": np.ones_like(prob[held], dtype=bool),
                "low": prob[held] < 0.25,
                "mixed": (prob[held] >= 0.25) & (prob[held] < 0.8),
                "high": prob[held] >= 0.8,
            }
            for key, v in vls.items():
                ph[key] = score(n[held], y[h], v[h])
                rep["source_control"][key] = {
                    k: float(ph[key][a].mean()) for k, a in cl.items()
                }
                write_array(OUT / f"{key}-source-control.npy", v[h])
            for other in METHODS[:-1]:
                rep["source_paired"][other] = {
                    k: blend.pair(ph["true"][a], ph[other][a], u[held][a], f[held][a])
                    for k, a in cl.items()
                }
        else:
            for k, v in vls.items():
                write_array(OUT / f"{k}-{s}.npy", v)
        print("projected", s, rep["scopes"], flush=True)
    for p in (OUT / "fit.json", Path(__file__).with_name("fit.json")):
        json_out(p, rep)


if __name__ == "__main__":
    run()
