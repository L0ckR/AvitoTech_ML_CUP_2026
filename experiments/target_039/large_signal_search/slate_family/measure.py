"""Learn within-slate positive-pair dependence under exact count conditioning."""
from __future__ import annotations

import argparse
from ctypes import CDLL, c_double, c_int
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer
import polars as pl
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from ..choice_expert.evaluate import BINS, FIT_END, RAW, TUNE_END, components, official_scorer, ranked_metrics, transfer
from ..exact_covisits.recent.data import HERE as RECENT
from ..exact_covisits.recent.evaluate import arrays
from ..exact_covisits.recent.release import apply
from ..organic_choices.evaluate import baselines
from experiments.neural_fulltrain_20261117.compare import ordinal, paired_bootstrap

HERE = Path(__file__).resolve().parent
TOPICS = Path("/tmp/avito-episode-return/candidates.parquet")
LIB = Path("/tmp/avito-slate-family.so")
LIMIT = 8
SEED = 35110
LENGTH = [20, 35, 51, 80, 120, 165, 220]


def code(path):
    lib = CDLL(str(path))
    d = ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    i = ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
    lib.losses.argtypes = [c_int, i, d, i, i, i, *(c_double for _ in range(4)), d]
    lib.predict.argtypes = [c_int, i, d, i, i, d, *(c_double for _ in range(4)), d]
    lib.losses.restype = lib.predict.restype = None
    return lib


class Rows:
    def __init__(self, feed, items, label, category, topic, score, library):
        starts, _ = components(feed)
        self.rows = len(feed)
        self.length = len(starts)
        self.lib = library
        self.order = np.lexsort((items, topic, category, feed))
        self.offsets = np.r_[starts, len(feed)].astype(np.int32)
        self.category = category[self.order].astype(np.int32)
        self.topic = topic[self.order].astype(np.int32)
        self.score = score[self.order].astype(np.float64)
        self.labels = label[self.order].astype(np.int32)

    def loss(self, params):
        result = np.empty(self.length)
        self.lib.losses(self.length, self.offsets, self.score, self.category, self.topic, self.labels, *params, result)
        return result

    def predict(self, params, mass):
        result = np.empty(self.rows)
        inp = np.empty_like(result)
        if mass.shape != (self.length, LIMIT + 1):
            raise ValueError("Count probabilities are not aligned to full slates")
        self.lib.predict(self.length, self.offsets, self.score, self.category, self.topic, np.ascontiguousarray(mass).ravel(),
                         *params, inp)
        result[self.order] = inp
        expected = mass[:, :LIMIT] @ np.arange(1, LIMIT+1) + mass[:, LIMIT]
        np.testing.assert_allclose(np.add.reduceat(result, self.offsets[:-1]), expected, rtol=3e-12, atol=6e-12)
        return result


def verify_math(library):
    rng = np.random.default_rng(SEED)
    errors = []
    for n in range(2, 9):
        category = rng.integers(0, 3, n)
        topic = category*3 + rng.integers(0, 3, n)
        scores = rng.normal(size=n)
        feed, item = np.ones(n, dtype=np.int32), np.arange(n, dtype=np.int32)
        params = (.91, 1.37, .46, -.23)
        for k in range(1, n+1):
            choices = np.asarray(list(combinations(np.arange(n), k)))
            scale = params[0] if k == 1 else params[1]
            phi = scores[choices].sum(1) * scale
            for q, group in [(2, category), (3, topic)]:
                group_labels = group[choices]
                same = group_labels[:, :, None] == group_labels[:, None, :]
                unordered = (same.sum(axis=(1, 2)) - k) / 2
                phi += params[q] * unordered
            weights = softmax(phi)
            y = np.isin(item, choices[-1]).astype(np.int32)
            mass = np.zeros((1, LIMIT+1))
            mass[0, k-1] = 1.
            model = Rows(feed, item, y, category, topic, scores, library)
            expect = np.array([weights[(choices == i).any(1)].sum() for i in item])
            got = model.predict(params, mass)
            loss = (logsumexp(phi) - phi[-1])/k
            errors.extend([float(np.max(np.abs(expect - got))), abs(loss - model.loss(params).item())])
    maximum = float(max(errors))
    assert maximum < 2e-12
    return {"enumerated_cases": len(errors)//2, "maximum_error": maximum}


def frozen_input():
    raw, fit, _, prev, _ = baselines()
    keys, old, recent = arrays("val")
    labels = raw.select("feed_id", "item_id", "target", "timestamp", "user_id")
    assert keys.cast(labels.select("feed_id", "item_id").schema).equals(labels.select("feed_id", "item_id"))
    source = (pl.scan_parquet(str(RAW / "*.parquet"))
              .select("feed_id", "item_id", "category_id", "target", "timestamp", "user_id",
                      pl.col("history__item_id").list.len().alias("history_length"))
              .explode("item_id", "target", "category_id").sort("feed_id", "item_id").collect())
    assert source.select(labels.columns).equals(labels)
    topic = pl.read_parquet(TOPICS).sort("feed_id", "item_id")
    assert topic.select(keys.columns).equals(keys)
    cat = source["category_id"].to_numpy().astype(np.int32)
    code = topic["node"].to_numpy().astype(np.int32)
    known = code >= 0
    np.testing.assert_array_equal(code[known] // 64, cat[known])
    # Noncoded rows remain able to pair at the known category level.
    code[~known] = -(np.flatnonzero(~known)+1)
    receipt = json.loads((RECENT / "results.json").read_text())
    f = labels["feed_id"].to_numpy()
    base = apply(prev["choice_release"], old, recent, f, receipt["weights"]["two_weights"])
    return source, fit, base, code, old | recent, receipt


def matched_groups(feeds, items, base, category, topic, starts, sizes):
    rank = ordinal(feeds, items, base)
    row_size = np.repeat(sizes, sizes)
    bucket = np.minimum(4, (5 * (row_size - rank) / row_size).astype(int))
    rng = np.random.default_rng(SEED)
    donor = np.arange(len(category))
    for start, n in zip(starts, sizes):
        segment = np.arange(start, start+n)
        for active in range(5):
            sub = segment[bucket[segment] == active]
            donor[sub] = rng.permutation(sub)
    np.testing.assert_array_equal(feeds[donor], feeds)
    np.testing.assert_array_equal(bucket[donor], bucket)
    return category[donor], topic[donor]


def pair_counts(y, category, topic, starts, sizes):
    n = len(starts)
    value = np.zeros((n, 3), np.int64)
    chunks = []
    for j, (start, size) in enumerate(zip(starts, sizes)):
        k = slice(start, start+size)
        selected = y[k] > 0
        cc = np.unique(category[k][selected], return_counts=True)[1]
        ss = np.unique(topic[k][selected], return_counts=True)[1]
        value[j] = [selected.sum()*(selected.sum()-1)//2, np.sum(cc*(cc-1)//2), np.sum(ss*(ss-1)//2)]
        chunks.append(len(np.unique(category[k])))
    return value, np.asarray(chunks)


def model_count(fit, counts, sizes, starts, cats, base, history, exact):
    pfit = np.eye(LIMIT+1)[np.minimum(counts, LIMIT+1)-1]
    bins = np.digitize(sizes, LENGTH)
    prior = np.zeros_like(pfit)
    distribution = pfit[fit].mean(0)
    for b in np.unique(bins):
        selected = fit & (bins == b)
        prior[bins == b] = (pfit[selected].sum(0)+12*distribution) / (selected.sum()+12)
    ent, gap, density, max_coverage = [], [], [], []
    for start, n in zip(starts, sizes):
        score = base[start:start+n]
        pr = softmax(score.astype(float))
        ent.append(-np.dot(pr, np.log(pr)))
        s = np.sort(score)
        gap.append(s[-1] - s[max(0, n-2)])
        density.append(float(s[-1]-np.median(s)))
        max_coverage.append(float(exact[start:start+n].mean()))
    x = np.column_stack((np.log1p(sizes), np.log1p(cats), np.log1p(history[starts]), ent, density, gap, max_coverage))
    x = np.column_stack((np.ones(len(x)), (x-x[fit].mean(0))/x[fit].std(0).clip(.02)))
    target = pfit[fit]
    ux = x[fit]

    def objective(v):
        b = v.reshape((x.shape[1], -1))
        z = ux @ b
        pred = softmax(z, axis=1)
        value = (logsumexp(z, axis=1) - (z*target).sum(axis=1)).mean() + .002*np.square(b[1:]).sum()
        grad = ux.T @ (pred-target) / len(target)
        grad[1:] += .004*b[1:]
        return value, grad.ravel()

    opt = minimize(objective, np.zeros(x.shape[1]*(LIMIT+1)), jac=True, method="L-BFGS-B",
                   options={"maxiter": 150, "ftol": 1e-10})
    assert opt.success, opt.message
    predicted = softmax(x @ opt.x.reshape(x.shape[1], -1), axis=1)

    # Disallow physically impossible counts. Integrate the residual IDCG
    # weight of K > LIMIT using the same early OOF strata in all arms.
    possible = sizes[:, None] >= np.arange(1, LIMIT+2)
    discount = 1/np.log2(np.arange(counts.max())+2)
    idcg = discount.cumsum()
    masses = {}
    tails = fit & (counts > LIMIT)
    any_tail_norm = (counts[tails]/idcg[counts[tails]-1]).mean()
    for name, prob in (("width", prior), ("learned", predicted)):
        prob *= possible
        prob /= prob.sum(1, keepdims=True)
        sample = np.r_[idcg[:LIMIT], 1.]
        effective = prob / sample
        for b in np.unique(bins):
            keep = tails & (bins == b)
            ratios = counts[keep]/idcg[counts[keep]-1]
            effective[bins == b, -1] *= (ratios.sum()+4*any_tail_norm)/(len(ratios)+4)
        masses[name] = effective
    return masses, {"prob": {"width": prior, "learned": predicted}, "true": pfit, "IDCG": idcg}


def fit_set(pairs, rng_match, valid, counts):
    fit1 = valid & (counts == 1)
    fitm = valid & (counts >= 2) & (counts <= LIMIT)

    def scale_objective(v):
        z = pairs.loss((v[0], v[1], 0., 0.))
        return z[fit1].mean()+z[fitm].mean()

    fit_scales = minimize(scale_objective, np.ones(2), method="L-BFGS-B", bounds=[(.15, 4.), (.15, 4.)],
                          options={"ftol": 1e-10})
    assert fit_scales.success, fit_scales.message
    scales = tuple(fit_scales.x.tolist())
    all_params = {"product": (*scales, 0., 0.)}
    for name, engine, dim in (("category", pairs, 1), ("nested", pairs, 2), ("shuffled", rng_match, 2)):
        def assoc(v):
            tail = (*v, 0.) if dim == 1 else tuple(v)
            return engine.loss((*scales, *tail))[fitm].mean() + .002*np.square(v).sum()
        result = minimize(assoc, np.zeros(dim), method="L-BFGS-B", bounds=[(-2., 2.)]*dim,
                          options={"ftol": 1e-10, "gtol": 2e-7})
        assert result.success, result.message
        all_params[name] = (*scales, *result.x.tolist(), *([0.] if dim == 1 else []))
    return all_params


def run(library):
    verified = verify_math(library)
    raw, fit, base, topic, exact, archive = frozen_input()
    f, i, y, t, u, cat = [raw[k].to_numpy() for k in ("feed_id", "item_id", "target", "timestamp", "user_id", "category_id")]
    starts, sizes = components(f)
    train = fit[starts]
    count = np.add.reduceat(y, starts).astype(np.int32)
    assert len(starts) == 14423 and train.sum() == 7533 and count.min() >= 1
    user = np.where(u[starts] > 0, u[starts], -1-f[starts].astype(np.int64))
    changed_cat, changed_topic = matched_groups(f, i, base, cat, topic, starts, sizes)
    pairs, breadth = pair_counts(y, cat, topic, starts, sizes)
    placebo_counts, _ = pair_counts(y, changed_cat, changed_topic, starts, sizes)
    true_engine = Rows(f, i, y, cat, topic, base, library)
    place_engine = Rows(f, i, y, changed_cat, changed_topic, base, library)
    pars = fit_set(true_engine, place_engine, train, count)
    report = {"mathematics": verified, "fit_feeds": int(train.sum()),
              "fit_multi_feeds": int((train & (count >= 2)).sum()),
              "fit_exact_multi_feeds": int((train & (count >= 2) & (count <= LIMIT)).sum()),
              "fits": {key: list(p) for key, p in pars.items()}, "waves": {}}
    print("Parameters", pars, flush=True)
    masses, count_data = model_count(train, count, sizes, starts, breadth, base, raw["history_length"].to_numpy(), exact)
    true_count_mass = np.zeros_like(masses["width"])
    usable = count <= LIMIT
    true_count_mass[np.flatnonzero(usable), count[usable]-1] = 1/count_data["IDCG"][count[usable]-1]
    true_count_mass[~usable, LIMIT] = count[~usable]/count_data["IDCG"][count[~usable]-1]
    engines = {"product": true_engine, "category": true_engine, "nested": true_engine, "shuffled": place_engine}
    losses = {k: engines[k].loss(p) for k, p in pars.items()}
    scores = {"incumbent": base}
    incumbent_order = ordinal(f, i, base)
    for k, v in pars.items():
        for mass_name in ("width", "learned"):
            z = engines[k].predict(v, masses[mass_name])
            if k == "product":
                # Under one item-weighting family, conditioning on any count
                # preserves base order. Replay the actual baseline ties.
                stable = ordinal(f, i, z)
                if np.mean(stable != incumbent_order) > .00001:
                    raise ValueError("Product mixture unexpectedly changes the baseline")
                scores[k+"_"+mass_name] = base
            else:
                scores[k+"_"+mass_name] = ordinal(f, i, z)
    for k in ("nested", "shuffled"):
        scores[k+"_true_count_ORACLE"] = ordinal(f, i, engines[k].predict(pars[k], true_count_mass))
    scales = pars["product"][:2]
    for magnitude in (-1.0, 0.5, 2.0, 4.0):
        params = (*scales, *(x*magnitude for x in pars["nested"][2:]))
        scores[f"strength_{magnitude}"] = ordinal(f, i, true_engine.predict(params, masses["learned"]))

    ref = official_scorer()
    bins = json.loads(BINS.read_text())["bins"]
    phase = t[starts]
    for name, cohort in (("early", (phase > FIT_END) & (phase <= TUNE_END)), ("late", phase > TUNE_END)):
        select = np.repeat(cohort, sizes)
        wave = report["waves"][name] = {"feeds": int(cohort.sum()), "candidates": int(select.sum()),
            "has_multiple_category_options": int((cohort & (breadth >= 2)).sum()),
            "multilabel_feeds": int((cohort & (count >= 2)).sum()),
            "exact_multilabel_feeds": int((cohort & (count >= 2) & usable).sum()),
            "count_above8": int((cohort & ~usable).sum()),
            "observed_pairs": int(pairs[cohort, 0].sum()),
            "pairs_same_cat": int(pairs[cohort, 1].sum()), "pairs_same_sid": int(pairs[cohort, 2].sum()),
            "placebo_pairs_same_cat": int(placebo_counts[cohort, 1].sum()), "placebo_pairs_same_sid": int(placebo_counts[cohort, 2].sum()),
            "count_logloss": {k: float(-np.log(p[cohort][count_data["true"][cohort] > 0]).mean())
                              for k, p in count_data["prob"].items()},
            "ndcg": {}, "paired": {}, "loss_at_observed_k": {}, "paired_likelihood": {}}
        report_mask = cohort & usable & (count >= 2)
        for k, l in losses.items():
            wave["loss_at_observed_k"][k] = float(l[report_mask].mean())
        for lhs, rhs in (("nested", "product"), ("nested", "category"), ("nested", "shuffled")):
            delta = losses[lhs][report_mask]-losses[rhs][report_mask]
            values = paired_bootstrap(delta, user[report_mask], count=3000)
            wave["paired_likelihood"][f"{lhs}_minus_{rhs}"] = {
                "logloss_delta": values["delta_ndcg"], "ci95": values["ci95"]}
        ff, ii, yy = f[select], i[select], y[select]
        ndcg, top = {}, {}
        for model, prediction in scores.items():
            z = prediction[select].astype(np.float32)
            ndcg[model], top[model] = ranked_metrics(z, ff, ii, yy)
            wave["ndcg"][model] = float(ndcg[model].mean())
            if not model.startswith("strength"):
                check = ref(pl.DataFrame({"feed_id": ff, "target": yy, "score": z}))
                np.testing.assert_allclose(ndcg[model].mean(), check["ndcg"], atol=1e-12, rtol=0)
        prior = archive["waves"][name]["versus_base"]["two_weights"]["ndcg"]
        np.testing.assert_allclose(ndcg["incumbent"].mean(), prior, atol=1e-12, rtol=0)
        s0 = sizes[cohort]
        truth = count[cohort] > 1
        for lhs, rhs in (
            ("category_width", "incumbent"), ("nested_width", "incumbent"),
            ("nested_width", "shuffled_width"), ("nested_learned", "incumbent"),
            ("nested_learned", "shuffled_learned"), ("nested_learned", "category_learned"),
            ("nested_true_count_ORACLE", "incumbent"), ("nested_true_count_ORACLE", "shuffled_true_count_ORACLE"),
        ):
            delta = ndcg[lhs]-ndcg[rhs]
            a, b = yy[top[lhs]] > 0, yy[top[rhs]] > 0
            wave["paired"][f"{lhs}_minus_{rhs}"] = {
                **paired_bootstrap(delta, user[cohort], count=3000),
                "multi_delta": float(delta[truth].mean()),
                "single_delta": float(delta[~truth].mean()),
                "public_length_delta": transfer(delta, s0, bins),
                "first_fixed": int((a & ~b).sum()), "first_lost": int((~a & b).sum()),
            }
        best = np.maximum.reduce([v for k, v in ndcg.items()
                                   if k.startswith("strength") or k in ("incumbent", "nested_learned")])
        wave["oracle_choose_pair_strength_or_keep"] = float((best-ndcg["incumbent"]).mean())
        print(name, wave["loss_at_observed_k"], wave["ndcg"], wave["oracle_choose_pair_strength_or_keep"], flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=LIB)
    p.add_argument("--output", type=Path, default=HERE / "results.json")
    arg = p.parse_args()
    r = run(code(arg.library))
    arg.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
