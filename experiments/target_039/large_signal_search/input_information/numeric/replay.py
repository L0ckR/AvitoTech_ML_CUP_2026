"""Check normalizer replay in the native dataset and enumerate all unlabelled test saturation."""

import ast
import hashlib
from pathlib import Path
import json
import numpy as np
import polars as pl

from .census import WORK, save
from .plateau import LOW, HIGH
from neural_data import FeedData
from item_priors import add_item_priors
from experiments.target_039.position_permutation.refit import train as native
from ...sequential_transducer.context_readout.fit import make_baseline
from ...catalog_comparisons.agent.pilot import moved_slots
from ...target_guided_updates.evaluate import FIT_END, TUNE_END, assess, components


def unclipped_source(f, i, y, t, b, fit, cal):
    p = np.load(WORK / "numeric.npz")
    source = np.load(WORK / "full-f5.npz")
    x = p["raw"][:, 4]
    ids = source["ids"]
    ix = np.searchsorted(ids, i).clip(max=len(ids) - 1)
    has = ids[ix] == i
    allmin = x == LOW
    allmax = x == HIGH
    sat = allmin | allmax
    exact = np.zeros(len(i), bool)
    exact[has] = np.isclose(x[has], source["attr"][ix[has]], atol=1e-7, rtol=0)
    side = np.where(allmin, 1, np.where(allmax, 2, 0))
    covered = has & sat

    def grouped(categorize):
        rows = np.flatnonzero(covered)
        code = (f[rows].astype("i8") * 128 + (p["cat"][rows] if categorize else 0)) * 3 + side[rows]
        order = np.argsort(code, kind="stable")
        st, n = components(code[order])
        seq = rows[order]
        group = np.arange(len(f))
        for j, k in zip(st[n > 1], n[n > 1]):
            rr = seq[j : j + k]
            group[rr] = rr[0]
        return group

    groups = {
        name: grouped(cat)
        for name, cat in [("known_any_degree_in_category", True), ("known_any_degree_any_category", False)]
    }
    out = {}
    for w, m in [
        ("fit", fit),
        ("prior", cal),
        ("early", (t > FIT_END) & (t <= TUNE_END)),
        ("late", t > TUNE_END),
    ]:
        baseline = assess(b[m], f[m], i[m], y[m])
        d = {}
        for k, g in groups.items():
            z = moved_slots(g[m], b[m], i[m], 100 * y[m].astype("f8"))
            d[k] = float((assess(z, f[m], i[m], y[m])["ndcg"] - baseline["ndcg"]).mean())
        out[w] = dict(
            all_observed_plateau_rows=int((m & sat).sum()),
            source_available_rows=int((m & covered).sum()),
            own_past_value_equals_boundary=int((m & covered & exact).sum()),
            source_has_any_interior_observation=int((m & covered & (source["interior"][ix] > 0)).sum()),
            potential_oracle=d,
        )
    return out


def main():
    state = native.load_state(666)
    norm = state["normalization"]
    names = state["feature_names"]
    mu = np.array(norm["mean"], "f4")
    sd = np.array(norm["scale"], "f4")
    priors = pl.read_parquet(native.PRIOR)
    templates = sorted((native.VAL / "impressions").glob("*.parquet"))[::17]
    d = FeedData(
        native.VAL,
        history_limit=256,
        features=pl.read_parquet([native.FEATURES / "val" / p.name for p in templates]),
        prior_table=priors,
        feature_names=names,
        files=templates,
    )
    d.set_normalization(norm)
    diff = 0
    candidate = 0
    for j in np.random.default_rng(6551129).choice(len(d), 64, replace=False):
        pair = d[int(j)]
        a, b = d.offsets[j : j + 2]
        official = pair["candidate_features"].numpy()
        direct = np.clip((d.features[a:b].numpy() - mu) / sd, -10, 10)
        diff += int(np.count_nonzero(direct.view("u4") != official.view("u4")))
        candidate += len(direct)
    assert diff == 0
    sat = np.zeros(len(names), "i8")
    invalid = sat.copy()
    total = 0
    parts = sorted((native.FEATURES / "test").glob("*.parquet"))
    for path in parts:
        frame = add_item_priors(pl.read_parquet(path), priors)
        v = frame.select(names).to_numpy().astype("f4")
        invalid += (~np.isfinite(v)).sum(0)
        z = (np.nan_to_num(v, nan=0, posinf=0, neginf=0) - mu) / sd
        sat += (abs(z) > 10).sum(0)
        total += len(v)
    data, base, old, _ = make_baseline()
    f, i, y, t, cal = (data[k] for k in ("f", "i", "y", "t", "prior"))
    report = unclipped_source(f, i, y, t, base, old, cal)
    root = native.ROOT
    original = (
        json.loads((native.TEACHER / "seed-666/run.json").read_text())
        if (native.TEACHER / "seed-666/run.json").is_file()
        else json.loads(open("/tmp/avito-fulltrain/results/train-r02/seed-666/run.json").read())
    )
    archive = Path("/tmp/avito-fulltrain/train-r02/run.py")
    original_source=ast.literal_eval(ast.parse(archive.read_text()).body[0].value)
    train_src=original_source["neural_train.py"];t=ast.parse(train_src);fun={a.name:ast.get_source_segment(train_src,a) for a in t.body if isinstance(a,ast.FunctionDef)}
    assert "autocast" not in fun["predictions"] and "torch.autocast" in fun["train_epoch"] and "dtype=torch.float16" not in original_source["neural_data.py"]
    hashes = {}
    for py in ["features.py", "neural_data.py", "neural_model.py", "neural_train.py", "neural_stream.py"]:
        now = hashlib.sha256((root / py).read_bytes()).hexdigest()
        assert hashlib.sha256(original_source[py].encode()).hexdigest()==original["source_sha256"][py]
        hashes[py] = dict(archived_payload_verified=True,
            submitted=original["source_sha256"][py], here=now, same=now == original["source_sha256"][py]
        )
    save(
        "replay",
        dict(
            native_feeds=64,
            native_candidate_tensors=candidate,
            total_feature_values=candidate * len(names),
            mismatches=diff,
            test_parts=len(parts),
            test_rows=total,
            test_missing=dict(zip(names, invalid.tolist())),
            test_saturated=dict(zip(names, sat.tolist())),
            actual_training_precision=original["training_precision"],
            source_hashes=hashes,
            availability=report,
        ),
    )


if __name__ == "__main__":
    main()
