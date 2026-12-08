"""Replay all fixed buyer-bag and full-data comparators in the deployed public score."""

import argparse
import json

import numpy as np
import polars as pl

from .train import WORK, SEEDS, save
from ..earlier.evaluate import by_method
from ....choice_expert.evaluate import R02
from ....cross_source_stack.strong import CACHED, WORK as STRONG
from ....graph_tokens_full.evaluate import map_to_archive
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import (
    FIT_END,
    TUNE_END,
    assess,
    compare,
    components,
    digest,
    official_scorer,
)
from experiments.neural_fulltrain_20261117.compare import ordinal


def actual_archive(seed, feed, item, labels):
    a = pl.read_parquet(R02 / f"seed-{seed}/validation_predictions.parquet").sort("feed_id", "item_id")
    for k, v in [("feed_id", feed), ("item_id", item), ("target", labels)]:
        np.testing.assert_array_equal(a[k], v)
    return a["score"].to_numpy()


def read_results(data, seeds):
    feed, item, labels, time = (data[k] for k in ("f", "i", "y", "t"))
    use = time > FIT_END
    rows = np.flatnonzero(use)
    ff, ii, yy = (x[use] for x in (feed, item, labels))
    archives = {}
    forecasts = {}
    metadata = {}
    for seed in seeds:
        archives[seed] = actual_archive(seed, ff, ii, yy)
        pack = WORK / f"seed-{seed}.npz"
        with np.load(pack) as z:
            whole = z["rows"]
            h = z["row_fold"] == -1
            np.testing.assert_array_equal(whole[h], rows)
            forecasts[seed] = {k: v[h] for k, v in by_method(z).items()}
        note = json.loads((WORK / f"seed-{seed}.json").read_text())
        assert note["short"] == 314 and note["standard"] == 471 and note["long"] == 942
        assert note["folds"] == [2511, 2511, 2511]
        metadata[str(seed)] = dict(
            precision="bf16 training, fp32 inference", predictions_sha256=digest(pack), configuration=note
        )
        # Parent identity needs an independent probe per seed; the adapted archive has a different role.
        file = CACHED.get(seed, STRONG / f"r02-pretrained-{seed}-val.parquet")
        ck = "raw" if seed in CACHED else "score"
        oo = pl.read_parquet(file, columns=["feed_id", "item_id", ck]).sort("feed_id", "item_id")
        assert np.array_equal(oo["feed_id"], feed) and np.array_equal(oo["item_id"], item)
        cached = oo[ck].to_numpy()[use].astype("f8")
        fresh = forecasts[seed]["production"].astype("f8")
        error = fresh - cached
        maximum = float(np.max(np.abs(error)))
        rms = float(np.sqrt(np.mean(error**2)))
        correlation = float(np.corrcoef(cached, fresh)[0, 1])
        # Historical representational caches used a different batching/kernel path.
        # Independent fresh FP32 replay from raw tensors is performed by audit.py.
        assert rms < 0.0006 and maximum < 0.005 and correlation > 0.999999, (
            seed,
            rms,
            maximum,
            correlation,
            file,
        )
        metadata[str(seed)]["parent_archive_rmse"] = rms
        metadata[str(seed)]["parent_archive_correlation"] = correlation
        metadata[str(seed)]["production_parent_replay_max_abs"] = maximum
        metadata[str(seed)]["production_archive_sha256"] = digest(file)
    return archives, forecasts, metadata


def oracle(results, labels, names, ref):
    nd = np.stack([results[k]["ndcg"] for k in names])
    top = np.stack([labels[results[k]["top"]] for k in names])
    baseline = results[ref]
    return dict(
        methods=names,
        mean_oracle_ndcg=float(nd.max(0).mean()),
        delta_vs_reference=float((nd.max(0) - baseline["ndcg"]).mean()),
        positives_at_first_if_member_known=int(top.max(0).sum()),
        reference_first_positives=int(labels[baseline["top"]].sum()),
        disagreements_at_first=int((np.ptp(top, axis=0) > 0).sum()),
    )


def compute(seed_list=SEEDS, temporary=False):
    d, b, _, meta = make_baseline()
    f, i, y, t = [d[k] for k in ("f", "i", "y", "t")]
    keep = t > FIT_END
    arc, allpred, receipt = read_results(d, seed_list)
    ff, ii, yy, tt, base = [a[keep] for a in (f, i, y, t, b)]
    assert len(ff) == 662210 and len(np.unique(ff)) == 6880
    names = list(allpred[seed_list[0]])
    maps = {}
    zero = []
    for s, p in allpred.items():
        maps[s] = {k: map_to_archive(v, arc[s], ff, ii) for k, v in p.items()}
        identity = map_to_archive(arc[s], arc[s], ff, ii)
        np.testing.assert_array_equal(identity, arc[s])
        zero.append(identity.astype("f8") - arc[s])
    n = len(seed_list)
    deltas = {k: sum((maps[s][k].astype("f8") - arc[s]) / 3 for s in seed_list) for k in names}
    protected = {k: (base.astype("f8") + z).astype("f4") for k, z in deltas.items()}
    protected["public"] = base
    protected["zero"] = (base.astype("f8") + np.sum(zero, axis=0) / 3).astype("f4")
    assert np.array_equal(protected["zero"].view("u4"), base.view("u4"))
    causal = {}
    for bag, full in [
        ("bag_mean", "full_mean"),
        ("bag_weights", "full_weights"),
        ("bag_weights", "full_long"),
        ("bag_mean", "full_long"),
        ("bag_weights", "full2pass"),
        ("bag_mean", "full2pass"),
    ]:
        causal[f"{bag}_against_{full}"] = (base.astype("f8") + deltas[bag] - deltas[full]).astype("f4")
    raw = {k: np.mean([allpred[s][k] for s in seed_list], axis=0, dtype="f8").astype("f4") for k in names}
    weighted_ranks = {
        k: ordinal(ff, ii, np.mean([ordinal(ff, ii, allpred[s][k]) for s in seed_list], axis=0, dtype="f8"))
        for k in names
    }
    important = ["bag_mean", "full_mean", "bag_weights", "full_weights", "full2pass", "full_long"]
    if n == 3 and not temporary:
        dest = WORK / "val-ensembles.parquet"
        temp = dest.with_suffix(".partial.parquet")
        pl.DataFrame(
            {
                "feed_id": ff,
                "item_id": ii,
                "target": yy,
                "public": base,
                **{k: protected[k] for k in important},
                **causal,
            }
        ).write_parquet(temp)
        temp.replace(dest)
    judge = official_scorer()
    waves = {}
    for wave, m in [("early", tt <= TUNE_END), ("late", tt > TUNE_END)]:
        fx, ix, yx = (v[m] for v in (ff, ii, yy))
        out = {}
        evaluate = lambda table, official: {
            k: assess(v[m], fx, ix, yx, judge if k in official else None) for k, v in table.items()
        }
        pp = evaluate(protected, {"public", *important})
        cc = evaluate(causal, set(causal))
        nr = evaluate(raw, set())
        rk = evaluate(weighted_ranks, set(important))
        for family, ss in [
            ("public_components", pp),
            ("standalone_logits", nr),
            ("standalone_rank_average", rk),
        ]:
            baseline = "public" if family == "public_components" else "production"
            nfeeds = len(ss[baseline]["ndcg"])
            lengths = components(fx)[1]
            vs = {
                k: {
                    ref: compare(ss[k], ss[ref], yx)
                    for ref in [baseline, "full0", "full_mean", "full_weights", "full2pass", "full_long"]
                    if ref != k
                }
                for k in important + ["bag0"]
            }
            out[family] = dict(
                full_ndcg={k: float(v["ndcg"].mean()) for k, v in ss.items()},
                versus=vs,
                oracle_bag_members=oracle(ss, yx, ["bag0", "bag1", "bag2"], baseline),
                oracle_full_members=oracle(ss, yx, ["full0", "full1", "full2"], baseline),
                oracle_bag_or_full_weights=oracle(ss, yx, ["bag_weights", "full_weights"], baseline),
            )
            if family == "public_components":
                out[family]["zero_bit_identical"] = np.array_equal(
                    protected["zero"][m].view("u4"), base[m].view("u4")
                )
                out[family]["lengths"] = {}
                for name, sel in [
                    ("5-50", lengths <= 50),
                    ("51-119", (lengths > 50) & (lengths < 120)),
                    ("120+", lengths >= 120),
                ]:
                    out[family]["lengths"][name] = dict(
                        feeds=int(sel.sum()),
                        bag_weights_minus_full_weights=float(
                            (ss["bag_weights"]["ndcg"][sel] - ss["full_weights"]["ndcg"][sel]).mean()
                        ),
                        bag_weights_minus_public=float(
                            (ss["bag_weights"]["ndcg"][sel] - ss["public"]["ndcg"][sel]).mean()
                        ),
                    )
        out["increment_relative_to_control"] = {k: compare(v, pp["public"], yx) for k, v in cc.items()}
        out["per_seed_native"] = {
            str(s): {k: float(assess(values[m], fx, ix, yx)["ndcg"].mean()) for k, values in preds.items()}
            for s, preds in allpred.items()
        }
        out["feeds"] = nfeeds
        out["rows"] = int(m.sum())
        waves[wave] = out
        print(
            "OUTER_METRICS",
            wave,
            {
                k: (
                    round(pp[k]["ndcg"].mean(), 7),
                    round(out["public_components"]["versus"][k]["public"]["delta"], 7),
                )
                for k in important
            },
            flush=True,
        )
    record = dict(
        public_leaderboard=0.3727161009,
        fit_feeds=7533,
        seeds=list(seed_list),
        fraction_per_seed=1 / 3,
        prior_sha256=meta["prior_sha256"],
        metadata=receipt,
        waves=waves,
    )
    if temporary:
        save("progress-independent-seeds-" + "-".join(map(str, seed_list)), record)
    else:
        save("results", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostic-seeds", type=int, nargs="+")
    args = parser.parse_args()
    compute(tuple(args.diagnostic_seeds), True) if args.diagnostic_seeds else compute()
