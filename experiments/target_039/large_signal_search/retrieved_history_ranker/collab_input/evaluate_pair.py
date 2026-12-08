"""Score both arms at the real arm's single calibration-only blend dose."""
import json

import numpy as np

from .. import evaluate as ev
from ..seed_pool import canonical


def measure(real_path, zero_path):
    keys, off = canonical("val")
    with np.load(ev.DATA) as packed:
        d = dict(packed)
    receipt = json.loads((ev.kernel.HERE / "submission.json").read_text())
    parent = ev.parent_validation(d, receipt)
    raw = {"real": ev.keyed_scores(real_path, keys), "zero": ev.keyed_scores(zero_path, keys)}
    zscores = {n: ev.standardized(x, off) for n,x in raw.items()}
    zp = ev.standardized(parent, off)
    selected = np.repeat(d["cal"], np.diff(off))
    f, i, y = (d[c][selected] for c in ("f", "i", "y"))
    curve = []
    for w in ev.GRID:
        value = ev.mixture(parent[selected], raw["real"][selected], zp[selected], zscores["real"][selected], w)
        curve.append(float(ev.assess(value, f, i, y)["ndcg"].mean()))
    weight = ev.GRID[int(np.argmax(curve))]
    blends = {n: ev.mixture(parent,x,zp,zscores[n],weight) for n,x in raw.items()}
    judge = ev.official_scorer()
    waves = {}
    for wave in ev.GROUPS:
        mask = np.repeat(d[wave], np.diff(off))
        f, i, y = (d[c][mask] for c in ("f", "i", "y"))
        methods = dict(parent=parent, **raw, blend_real=blends["real"], blend_zero=blends["zero"])
        values = {n: ev.assess(x[mask], f, i, y, judge) for n,x in methods.items()}
        comparisons = (("real","zero"), ("real","parent"), ("zero","parent"),
                       ("blend_real","parent"), ("blend_zero","parent"), ("blend_real","blend_zero"))
        waves[wave] = dict(feeds=int(d[wave].sum()), candidates=len(y),
                           ndcg={n:a["summary"]["ndcg"] for n,a in values.items()},
                           paired={a+"_vs_"+b:ev.compare(values[a],values[b],y) for a,b in comparisons})
    checks = ("real_vs_zero","blend_real_vs_parent","blend_real_vs_blend_zero")
    return dict(rows_checked=len(keys), parent_sha=ev.PARENT_SHA, parent_public=ev.PUBLIC, data_sha=ev.DATA_SHA,
                predictions={"real":ev.sha(real_path), "zero":ev.sha(zero_path)},
                grid=list(ev.GRID), calibration_real_ndcg=curve, shared_weight=weight, waves=waves,
                passes_predeclared_checks=bool(weight>0 and all(waves[w]["paired"][k]["delta"]>0
                                                               for w in ("early","late") for k in checks)))
