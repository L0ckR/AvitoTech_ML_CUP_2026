"""Look up strictly earlier clicks and distinct, older interactions of a returning buyer."""

import hashlib
import json

import numpy as np
from scipy.optimize import minimize
from avito_ranker.data.flatten import read_feeds, read_flat, read_item_embeddings, rows_of_feeds
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.finetune import check_folds, user_folds

from ..fdx_pilot.adapt import temporal_split
from ..fdx_pilot.train import training_indices, write_array
from .train import OUT


DEST = OUT.parent / "prior"
NAMES = (
    "click_cos",
    "new_click_cos",
    "new_click_mean",
    "skipped_cos",
    "positive_minus_skip",
    "old_views_cos",
    "old_strong_cos",
    "click_category",
    "old_category",
    "prior_user_cos",
    "positive_exact",
)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def row_spans(table):
    return [table[k].to_numpy() for k in ("cand_off", "M", "hist_off", "H", "timestamp", "user_id")]


def features(name, tr, roster):
    target = read_feeds(name)
    co, n, ho, h, ts, user = row_spans(target)
    tc, tn, th, tlen, tts, tu = row_spans(tr)
    ci, ce, cat, history = [
        read_flat(name, f) for f in ("cand_item_id", "cand_emb_idx", "cand_category_id", "hist_item_id")
    ]
    ids, ei, cats, label, pos, hi, he, hcat, typ, old_user = [
        read_flat("train", f)
        for f in (
            "cand_item_id",
            "cand_emb_idx",
            "cand_category_id",
            "cand_target",
            "cand_pos",
            "hist_item_id",
            "hist_emb_idx",
            "hist_category_id",
            "hist_event_type",
            "user_emb",
        )
    ]
    old_bank, bank = read_item_embeddings("train"), read_item_embeddings(name)
    eligible = roster[(tu[roster] > 0) & np.isin(tu[roster], user[user > 0])]
    past = {}
    for feed in eligible:
        past.setdefault(tu[feed], []).append(feed)
    result = np.zeros((int(n.sum()), len(NAMES)), np.float32)
    matched = np.zeros(len(target), bool)
    report = {"all_feeds": len(target), "matched": 0, "usable_prior_positive": 0, "extra_history": 0}
    for i, uid in enumerate(user):
        if uid not in past:
            continue
        donors = sorted(past[uid], key=tts.__getitem__, reverse=True)[:4]
        if max(tts[d] for d in donors) >= ts[i]:
            raise ValueError("A source feed for buyer memory must be strictly earlier")
        c = slice(co[i], co[i] + n[i])
        rows_e = ce[c]
        x = unit(bank[np.maximum(rows_e, 0)].astype("f4"))
        x[rows_e < 0] = 0
        observed = set(history[ho[i] : ho[i] + h[i]].tolist())
        positives, skips, older, visited = [], [], [], set()
        for d in donors:
            r = np.arange(tc[d], tc[d] + tn[d])
            click = r[label[r] > 0]
            positives.extend(click.tolist())
            if len(click):
                exposed = r[(label[r] == 0) & (pos[r] <= pos[click].max())]
                top = exposed[np.argsort(pos[exposed])[:16]]
                skips.extend(top.tolist())
            for j in range(th[d], th[d] + tlen[d]):
                item = hi[j]
                if item > 0 and item not in observed and item not in visited:
                    older.append(j)
                    visited.add(item)
        positives = np.asarray(positives, "i8")
        skips = np.asarray(skips, "i8")[:64]
        older = np.asarray(older, "i8")[:192]
        fresh = positives[~np.isin(ids[positives], list(observed))]
        strong = older[np.isin(typ[older], (4, 5, 6, 8))]
        arr = result[c]

        def similarity(indices, source, mean=False):
            emb = source[indices]
            emb = emb[emb >= 0]
            if not len(emb):
                return np.zeros(len(x), "f4")
            sims = x @ unit(old_bank[emb].astype("f4")).T
            return sims.mean(1) if mean else sims.max(1)

        arr[:, 0] = similarity(positives, ei)
        arr[:, 1] = similarity(fresh, ei)
        arr[:, 2] = similarity(fresh, ei, True)
        arr[:, 3] = similarity(skips, ei)
        arr[:, 4] = arr[:, 0] - arr[:, 3]
        arr[:, 5] = similarity(older, he)
        arr[:, 6] = similarity(strong, he)
        if len(positives):
            arr[:, 7] = (cat[c, None] == cats[positives][None]).mean(1)
            arr[:, 10] = np.isin(ci[c], ids[positives]).astype("f4")
        if len(older):
            arr[:, 8] = (cat[c, None] == hcat[older][None]).mean(1)
        arr[:, 9] = x @ unit(old_user[donors[0]].astype("f4"))
        arr -= arr.mean(0)
        arr /= np.maximum(arr.std(0), 0.06)
        np.clip(arr, -5, 5, out=arr)
        matched[i] = True
        report["matched"] += 1
        report["usable_prior_positive"] += bool(len(fresh))
        report["extra_history"] += bool(len(older))
    print(name, report, flush=True)
    return result, matched, report


def fit(theta_x, base, y, sizes, ids, offsets):
    rows = rows_of_feeds(offsets[ids], sizes[ids])
    x = theta_x[rows].astype("f8")
    b = base[rows].astype("f8")
    t = y[rows].astype("f8")
    n = sizes[ids]
    starts = np.r_[0, np.cumsum(n[:-1])]
    gt = t / np.repeat(np.add.reduceat(t, starts).clip(1), n)

    def objective(w):
        s = b + x @ w
        z = s - np.repeat(np.maximum.reduceat(s, starts), n)
        ez = np.exp(z)
        sumz = np.add.reduceat(ez, starts)
        pr = ez / np.repeat(sumz, n)
        value = -(gt * (z - np.repeat(np.log(sumz), n))).sum() / len(n) + 0.05 * w @ w
        grad = x.T @ (pr - gt) / len(n) + 0.1 * w
        return value, grad

    return minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x.astype("f4")


def main():
    DEST.mkdir(exist_ok=True)
    tr = read_feeds("train")
    roster = training_indices(len(tr), 630242, 20261202)[:630241]
    assert len(np.unique(roster)) == len(roster) <= len(tr) // 5
    val, early_fit, waves = temporal_split()
    y = read_flat("val", "cand_target")
    sizes = val["M"].to_numpy()
    off = val["cand_off"].to_numpy()
    x, match, vr = features("val", tr, roster)
    xt, _, trp = features("test", tr, roster)
    report = {
        "source_roster_sha256": hashlib.sha256(roster.astype("<i8")).hexdigest(),
        "val": vr,
        "test": trp,
        "features": NAMES,
    }
    for name, parent in [
        ("strict", OUT / "source-val.npy"),
        ("full-control", OUT.parent.parent / "fdx-pilot-all" / "fdx-val.npy"),
    ]:
        base = np.load(parent)
        test = np.load(parent.with_name(parent.name.replace("-val", "-test")))
        before = ndcg_per_feed(base, y, off, sizes)
        folds = user_folds(val["user_id"].to_numpy(), 5)
        check_folds(val["user_id"].to_numpy(), folds)
        held = waves["early"] | waves["late"]
        for variant, sets in [("temporal", [(early_fit, np.flatnonzero(held))]), ("oof", folds)]:
            v = base.copy()
            test_delta = np.zeros(len(test), "f4")
            weights = []
            for train, valid in sets:
                fit_users = train[match[train]]
                w = fit(x, base, y, sizes, fit_users, off)
                valid = valid[match[valid]]
                rows = rows_of_feeds(off[valid], sizes[valid])
                v[rows] += x[rows] @ w
                test_delta += xt @ w / len(sets)
                weights.append(w.tolist())
            after = ndcg_per_feed(v, y, off, sizes)
            panels = waves if variant == "temporal" else {"all": np.ones(len(sizes), bool), **waves}
            report[name + "-" + variant] = {
                "weights": weights,
                "waves": {
                    k: {
                        "ndcg": float(after[m].mean()),
                        "delta": float((after[m] - before[m]).mean()),
                        "matched_delta": float((after[m & match] - before[m & match]).mean()),
                    }
                    for k, m in panels.items()
                },
            }
            if name == "strict":
                write_array(DEST / f"{variant}-val.npy", v)
                write_array(DEST / f"{variant}-test.npy", test + test_delta)
            print(name, variant, report[name + "-" + variant]["waves"], flush=True)
    (DEST / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
