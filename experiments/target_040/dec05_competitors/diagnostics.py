"""Use labels after scoring to locate errors; all oracle numbers are diagnostic only."""

import json
import numpy as np
from .. import validation
from ..dec04_ensemble.mixer import layout
from ..dec04_readout.ridge import bootstrap, score
from ..dec04_signal.competition import load
from .graph import OUT
from .transfer import BASES


def check(mode):
    base_name, base_dir, files = BASES[mode]
    f, off, n, group = layout("val")
    late = f["timestamp"].to_numpy() > validation.TUNE_END
    y = load("val", "cand_target")
    cat = load("val", "cand_category_id")
    a = np.load(base_dir / f"{files[1]}.npy")
    graph = np.load(OUT / "val-graph.npy", mmap_mode="r")
    methods = ("base", "clicked_categories", "within_category", "local", "placebo")
    slates = {name: [] for name in methods}
    coverage = {
        key: 0
        for key in (
            "local",
            "placebo",
            "baseline_top1_miss",
            "baseline_top1_hit",
            "multi_category",
        )
    }
    for i in np.flatnonzero(late):
        rows = slice(off[i], off[i] + n[i])
        c = cat[rows]
        label = y[rows]
        ranking = np.argsort(-a[rows], kind="stable")
        top = ranking[0]
        if len(np.unique(c)) > 1:
            coverage["multi_category"] += 1
        coverage["baseline_top1_miss" if label[top] == 0 else "baseline_top1_hit"] += 1
        active = np.isin(c, np.unique(c[label == 1]))
        category_order = ranking[np.argsort(~active[ranking], kind="stable")]
        within_order = ranking.copy()
        for cc in np.unique(c):
            pos = c[ranking] == cc
            items = ranking[pos]
            within_order[pos] = items[
                np.argsort(-label[items].astype("i2"), kind="stable")
            ]
        rank = {
            "base": ranking,
            "clicked_categories": category_order,
            "within_category": within_order,
        }
        for key in ("local", "placebo"):
            idx = graph[key][off[i] + top][graph["sim"][off[i] + top] > -0.99]
            possible = idx[label[idx] == 1]
            rr = ranking.copy()
            if len(possible) and label[top] == 0:
                coverage[key] += 1
                best = np.flatnonzero(np.isin(rr, possible))[0]
                rr[0], rr[best] = rr[best], rr[0]
            rank[key] = rr
        for key, rr in rank.items():
            output = np.empty(len(rr), dtype="f4")
            output[rr] = np.arange(len(rr), 0, -1)
            slates[key].append(output)
    values = {
        name: score(n[late], y[late[group]], np.concatenate(v))
        for name, v in slates.items()
    }
    rawbase = score(n, y, a)[late]
    # Stable ties in this diagnostic are always broken identically in all arms.
    u = f["user_id"].to_numpy()[late]
    fi = f["feed_id"].to_numpy()[late]
    result = dict(
        base=base_name,
        forward_late=len(u),
        coverage=coverage,
        raw_ndcg=float(rawbase.mean()),
        stable_tie_base=float(values["base"].mean()),
        methods={},
    )
    for name, v in values.items():
        d = v - values["base"]
        result["methods"][name] = dict(
            ndcg=float(v.mean()), gain=float(d.mean()), ci95=bootstrap(d, u, fi, 56878)
        )
    d = values["local"] - values["placebo"]
    result["local_minus_placebo"] = dict(
        delta=float(d.mean()), ci95=bootstrap(d, u, fi, 78823)
    )
    return result


if __name__ == "__main__":
    data = {name: check(name) for name in ("full", "ep2")}
    (OUT / "diagnostics.json").write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data), flush=True)
