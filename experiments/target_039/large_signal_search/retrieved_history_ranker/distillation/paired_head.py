"""Compare click-only, genuine r02 distillation and shuffled distillation on unseen graph menus."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from .. import evaluate as ev, train
from ..collab_input import pair
from ..collab_input.continue_graph import tag
from ..seed_pool import canonical
from . import head_rows, teacher

HERE = Path(__file__).resolve().parent
ARMS = ("click", "kd", "shuffled")
RIDGE = .03
ISSUED_SHA = "bfa07916940080a179eecd70969f22048d3b8f9ab61db4c98c36bdf895f1754e"


def arrays(split, part):
    shard = train.Shard(split, part)
    files = head_rows.names(split, part)
    receipt = json.loads(files["receipt"].read_text())
    expected = {k:ev.sha(shard.path/f"{k}.npy") for k in ("feed","iid","offset")}
    if expected != receipt["native_keys"] or receipt["rows"] != len(shard.iid):
        raise ValueError("The feature matrix and shard use different candidate keys")
    for k in ("hidden","score"):
        if ev.sha(files[k]) != receipt[k + "_sha"]:
            raise ValueError("Feature data differs from its recorded digest")
    return (shard, np.load(files["hidden"], mmap_mode="r"),
            np.load(files["score"], mmap_mode="r"), receipt["model_sha"])


def softmax(x, offsets):
    n = np.diff(offsets)
    centered = x-np.repeat(np.maximum.reduceat(x, offsets[:-1]), n)
    ex = np.exp(centered)
    return ex/np.repeat(np.add.reduceat(ex, offsets[:-1]), n)


def train_panels():
    excluded = np.unique(np.concatenate([pair.excluded_buyers(), *[
        train.Shard("test", part).uid for part in train.parts("test")
    ]]))
    excluded = excluded[excluded > 0]
    panels, rosters = [], []
    for part in head_rows.PARTS:
        s,h,base,model_sha = arrays("train", part)
        path = teacher.OUT/f"{part:03d}.npy"
        info = json.loads(path.with_suffix(".json").read_text())
        if info["logit_sha256"] != ev.sha(path) or any(info["key_sha256"][k]!=ev.sha(s.path/f"{k}.npy")
                                                       for k in ("feed","offset","iid","pos")):
            raise ValueError("Teacher probabilities and student menus are misaligned")
        logits = np.load(path,mmap_mode="r")
        y = np.maximum(np.asarray(s.target, dtype="f4"), 0.)
        positives = np.add.reduceat(y,s.offset[:-1])
        keep = ~np.isin(s.uid, excluded) & (positives>0)
        n = s.size[keep]
        rows = np.repeat(keep,s.size)
        off = np.r_[0,n.cumsum()].astype("i8")
        clicks = y[rows]/np.repeat(positives[keep], n)
        q = softmax(logits[rows], off)
        np.testing.assert_allclose(np.add.reduceat(q.astype("f8"), off[:-1]), 1., atol=8e-7, rtol=0.)
        random = q.copy()
        rng = np.random.default_rng(9816 + part)
        for start,end in zip(off[:-1],off[1:]):
            rng.shuffle(random[start:end])
        probs = {"click":clicks,"kd":.5*(clicks+q),"shuffled":.5*(clicks+random)}
        h = h[rows].astype("f4")
        h -= np.repeat(np.add.reduceat(h,off[:-1])/n[:,None], n, axis=0).astype("f4")
        panels.append((h, np.array(base[rows]), off, probs))
        rosters.append(dict(part=part,feeds=int(keep.sum()),rows=int(rows.sum()),model_sha=model_sha,
                            excluded_known_buyers=int(np.isin(s.uid, excluded).sum()),
                            teacher_sha=info["logit_sha256"],teacher_models=info["checkpoint_sha256"]))
    if len({r["model_sha"] for r in rosters})!=1 or rosters[0]["teacher_models"]!=rosters[-1]["teacher_models"]:
        raise ValueError("Training panels used different frozen models")
    scale = np.sqrt(sum(np.einsum("ij,ij->j",h,h,dtype="f8") for h,_,_,_ in panels)
                    /sum(len(h) for h,_,_,_ in panels)).clip(.03)
    for h,_,_,_ in panels:
        h /= scale
    return panels, scale, rosters


def fit():
    panels, scale, roster = train_panels()
    count = sum(len(off)-1 for _,_,off,_ in panels)
    weights, stats = {}, {}
    for arm in ARMS:
        def objective(weight):
            loss = 0.
            grad = np.zeros_like(weight)
            for h,s,off,targets in panels:
                z = s.astype("f8") + (h @ weight.astype("f4")).astype("f8")
                q = softmax(z, off)
                target = targets[arm]
                loss -= float(np.dot(target.astype("f8"), np.log(q)))
                grad += h.T @ (q-target).astype("f4")
            return loss/count+RIDGE*.5*(weight@weight), grad/count+RIDGE*weight
        result = minimize(objective, np.zeros_like(scale), jac=True, method="L-BFGS-B",
                          options={"ftol":1e-10,"gtol":2e-5,"maxiter":100,"maxls":35})
        if not np.isfinite(result.fun) or not np.isfinite(result.x).all() or np.max(np.abs(result.jac)) > 4e-4:
            raise ValueError(f"Head optimization did not converge for {arm}: {result.message}, {result.jac}")
        weights[arm] = (result.x/scale).tolist()
        stats[arm] = dict(steps=int(result.nit),objective=float(result.fun),gradient_inf=float(abs(result.jac).max()))
    doc = dict(arms=weights,train=roster,ridge=RIDGE,teacher_mass=.5,stats=stats,
               target_shuffling="Independent permutation of complete within-feed teacher probability vectors")
    ev.write_report(HERE/"paired-head-fit.json",doc)
    return doc


def forecasts(split, doc):
    keys, off = canonical(split)
    graph_path = train.PRED / f"{tag(666)}-80-{split}.parquet"
    base = ev.keyed_scores(graph_path, keys)
    weight = np.array([doc["arms"][arm] for arm in ARMS],dtype="f4").T.copy()
    frames = []
    for part in train.parts(split):
        s,h,raw,model_sha = arrays(split,part)
        if model_sha!=doc["train"][0]["model_sha"]:
            raise ValueError("Inference and training use different backbones")
        update = h.astype("f4") @ weight
        frames.append(pl.DataFrame(dict(feed_id=np.repeat(s.feed,s.size),item_id=s.iid,
                                         cpu=raw,**{a:update[:,j] for j,a in enumerate(ARMS)})))
    all_rows = pl.concat(frames).sort(ev.KEY)
    if not all_rows.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Candidate keys do not cover the official split")
    agreement = float(np.corrcoef(base, all_rows["cpu"].to_numpy())[0,1])
    if agreement<.995:
        raise ValueError("CPU and released GPU backbone logits disagree")
    logits = {arm:(base+all_rows[arm].to_numpy()).astype("f4") for arm in ARMS}
    return keys,off,base,logits,agreement


def evaluate(doc):
    keys,off,base,logits,agreement = forecasts("val", doc)
    with np.load(ev.DATA) as archive:
        data = dict(archive)
    ev.validate_groups(data)
    if ev.sha(ev.DATA) != ev.DATA_SHA:
        raise ValueError("Official local labels or split have changed")
    np.testing.assert_array_equal(off, data["off"])
    parent = ev.parent_validation(data,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    parent_z = ev.standardized(parent,off)
    blends = {arm:ev.mixture(parent, raw, parent_z, ev.standardized(raw,off), .5)
              for arm,raw in {"issued":base,**logits}.items()}
    previous = json.loads((pair.HERE/f"{tag(666)}-80-source-metrics.json").read_text())
    if previous["release"]["sha256"]!=ISSUED_SHA or previous["selected_weight"]!=.5:
        raise ValueError("Issued control or parent mixture changed")
    judge = ev.official_scorer()
    waves = {}
    for name in ev.GROUPS:
        m = np.repeat(data[name], np.diff(off))
        f,i,y = (data[k][m] for k in ("f","i","y"))
        a = {k:ev.assess(x[m],f,i,y,judge) for k,x in blends.items()}
        np.testing.assert_allclose(a["issued"]["summary"]["ndcg"],previous["waves"][name]["selected_ndcg"],atol=1e-12,rtol=0.)
        delta = {k+"_vs_"+j:ev.compare(a[k],a[j],y) for k,j in
                 (("kd","issued"),("kd","click"),("kd","shuffled"),("click","issued"),("shuffled","issued"))}
        waves[name]=dict(ndcg={k:v["summary"]["ndcg"] for k,v in a.items()}, paired=delta)
    pass_kd = all(waves[w]["paired"]["kd_vs_"+j]["delta"]>0 for w in ("early","late") for j in ("issued","click","shuffled"))
    result=dict(criterion_passed=pass_kd,weight_to_parent=.5,issued_sha=ISSUED_SHA,waves=waves,
                cpu_gpu_correlation=agreement,fit_sha=ev.sha(HERE/"paired-head-fit.json"))
    ev.write_report(HERE/"paired-head-metrics.json",result)
    for name,v in waves.items():
        print(name, v["ndcg"], flush=True)
    return result


def release(doc):
    report=json.loads((HERE/"paired-head-metrics.json").read_text())
    if not report["criterion_passed"] or report["fit_sha"]!=ev.sha(HERE/"paired-head-fit.json"):
        raise ValueError("Only a verified outperforming frozen fit can be released")
    keys, _, _, logits, _ = forecasts("test", doc)
    path = head_rows.WORK/"distilled-test.parquet"
    keys.with_columns(pl.Series("score",logits["kd"])).write_parquet(path)
    card = ev.build_test(path,HERE/"submission-distilled-graph-head.parquet",.5)
    ev.write_report(HERE/"paired-head-release.json",card)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","validate","release"))
    which=parser.parse_args().stage
    if which=="fit":
        fit()
    else:
        doc=json.loads((HERE/"paired-head-fit.json").read_text())
        (evaluate if which=="validate" else release)(doc)
