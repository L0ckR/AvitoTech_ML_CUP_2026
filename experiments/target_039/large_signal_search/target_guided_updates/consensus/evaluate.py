"""Compare the source-selection residual and controls on protected calibration and two full waves."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from ..evaluate import (FIT_END, GRID, PRIOR, RAW, SEEDS, TUNE_END, assess, compare,
                        components, digest, merge, official_scorer, per_feed_ndcg, sup)

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-target-guided-consensus")
ARMS = ("real", "shuffled", "uniform", "direct")
PRIMARY = "real_minus_uniform"
CONTROLS = ("shuffled_minus_uniform", "direct")


def inputs():
    verified = json.loads((HERE.parent / "evaluation-inputs.json").read_text())
    file = PRIOR / "prep.npz"
    assert digest(file) == verified["prior_sha256"]
    with np.load(file) as z:
        d = {k:z[k] for k in ("f", "i", "t", "y", "b", "prior")}
    f, i, t, y, prior = (d[k] for k in ("f", "i", "t", "y", "prior"))
    raw = (pl.scan_parquet(str(RAW / "*.parquet")).select("feed_id","item_id","timestamp","target")
           .explode("item_id","target").sort("feed_id","item_id").collect())
    for key, arr in (("feed_id",f),("item_id",i),("timestamp",t),("target",y)):
        np.testing.assert_array_equal(raw[key],arr)
    st, n = components(f)
    for tag, arr in (("size",n),("feed",f[st]),("item",i),("target",y),("timestamp",t[st])):
        np.testing.assert_array_equal(sup("val",tag),arr)
    assert prior[st].sum() == 2524 and np.array_equal(prior,np.repeat(prior[st],n))
    assert t[prior].max() < t[t>FIT_END].min()
    return d, verified


def predictions(n):
    traces = {}
    by_seed = {}
    for arm in ARMS:
        by_seed[arm] = {}
        for seed in SEEDS:
            path = WORK / f"{arm}-{seed}-val.npy"
            val = np.load(path, mmap_mode="r")
            assert val.dtype == np.float32 and val.shape == (n,) and np.isfinite(val).all()
            traces[path.name] = digest(path)
            by_seed[arm][seed] = val
    for arm in ("real", "shuffled"):
        by_seed[arm+"_minus_uniform"] = {
            seed:by_seed[arm][seed].astype("f8")-by_seed["uniform"][seed] for seed in SEEDS}
    return by_seed, traces


def check_export(by_seed):
    import torch
    from ...full_list_sampling.train import Scorer

    torch.set_num_threads(2)
    sample = np.sort(np.random.default_rng(46108).choice(len(sup("val","base")),384,replace=False))
    rows = torch.from_numpy(sup("val","base")[sample])
    details = {}
    with torch.inference_mode():
        for seed in SEEDS:
            init = Path("/tmp/avito-all-shards-transport") / f"ordinary-{seed}.pt"
            state = torch.load(init,map_location="cpu",weights_only=True)
            model = Scorer(state["mean"],state["deviation"]).eval()
            model.load_state_dict(state)
            original = model(rows)
            details[seed] = {"initial_sha256":digest(init), "arms":{}}
            for arm in ARMS:
                file = WORK / f"{arm}-{seed}.pt"
                weights = torch.load(file,map_location="cpu",weights_only=True)
                model.load_state_dict(weights)
                local = (model(rows)-original).numpy()
                error = float(np.abs(local-by_seed[arm][seed][sample]).max())
                assert error < 2e-5
                details[seed]["arms"][arm] = dict(max_abs_error=error,sha256=digest(file))
    return details


def check_receipts(d):
    f, t, cal = (d[k] for k in ("f", "t", "prior"))
    start, _ = components(f)
    f, t, cal = f[start], t[start], cal[start]
    u = sup("val","uid")
    later = t > FIT_END
    clean = ((t < t[cal].min()) & ~np.isin(u, u[(later | cal) & (u > 0)]))
    use = np.flatnonzero(clean)
    assert len(use) == 5006
    buyers = np.where(u[use] > 0, u[use], f[use]).astype(np.uint64)
    groups = (buyers*np.uint64(11400714819323198485)) >> 63
    known = [u[use][(groups==j)&(u[use]>0)] for j in (0,1)]
    assert not np.intersect1d(*known).size
    inner = (buyers * np.uint64(15111065706836454659)) >> 63
    sizes = [int((groups == j).sum()) for j in (0,1)]
    inner_sizes = []
    for g in (0,1):
        for held in (0,1):
            score = use[(groups==g)&(inner==held)]
            learn = use[(groups==g)&(inner!=held)]
            assert not np.intersect1d(u[score][u[score]>0],u[learn][u[learn]>0]).size
            assert not np.intersect1d(learn,use[groups!=g]).size
            inner_sizes.append(len(score))
    prod_time = sup("source","timestamp")
    source = np.flatnonzero(prod_time <= np.quantile(prod_time,.9,method="lower"))
    out = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed+72033)
        for _ in range(3):
            rng.permutation(use)
        order = hashlib.sha256(rng.permutation(source).tobytes()).hexdigest()
        r = json.loads((HERE/f"training-{seed}.json").read_text())
        for k in ARMS:
            assert r[k]["source_order_sha256"] == order and r[k]["target_sizes"] == sizes
            assert r[k]["calibration_folds"] == inner_sizes
            assert r[k]["steps"] == 237 and r[k]["source"] == (0 if k=="direct" else len(source))
        recent = r["real"]["refresh"]
        assert [row["step"] for row in recent] == list(range(0,237,40))
        assert all(abs(row["source_rho"]) <= 1 and -1.001 <= row["cosine"] <= 1.001 for row in recent)
        out[seed] = dict(known_buyer_overlap=0,clean_sizes=sizes,internal_calibration_sizes=inner_sizes,source_order_sha256=order,
                         effective_fraction=r["real"]["mean_effective_fraction"],
                         gradient_refreshes=recent)
    return out


def check_tied_surrogate():
    import torch
    from .train import lambda_loss

    # Multiple positives, equal scores of different labels and padding are intentional.
    labels=np.array([[1,0,1,0,1,0],[1,0,1,0,0,0]],"i4")
    logits=np.array([[1,1,1,2,0,0],[0,0,2,2,5,6]],"f4")
    valid=np.arange(6)[None,:]<np.array([6,4])[:,None]
    reference=0.
    grad=np.zeros_like(logits,dtype="f8")
    for row in range(len(logits)):
        n=int(valid[row].sum())
        y=labels[row,:n]
        z=logits[row,:n]
        order=np.lexsort((np.arange(n),y,-z))
        ranks=np.argsort(order)
        discounts=1/np.log2(np.arange(n)+2)
        idcg=discounts[:y.sum()].sum()
        for a in np.flatnonzero(y):
            for b in np.flatnonzero(y==0):
                w=abs(discounts[ranks[a]]-discounts[ranks[b]])/(idcg*(n-y.sum())*len(logits))
                margin=float(z[b]-z[a])
                reference+=w*np.logaddexp(0.,margin)
                update=w/(1+np.exp(-margin))
                grad[row,b]+=update
                grad[row,a]-=update
    x=torch.zeros(logits.size,dtype=torch.float32,requires_grad=True)
    target={"base":torch.from_numpy(logits.ravel()),"y":torch.from_numpy(labels.ravel()),"x":x}
    risk=lambda_loss(lambda a:a,torch.arange(logits.size).reshape(logits.shape),
                     torch.from_numpy(valid),target,torch.zeros_like(x))
    risk.backward()
    loss_error=abs(risk.item()-reference)
    grad_error=float(np.max(abs(x.grad.detach().numpy().reshape(grad.shape)-grad)))
    assert max(loss_error,grad_error)<3e-7
    return {"synthetic_feeds":2,"max_derivative_error":grad_error,"absolute_loss_error":loss_error,
            "training_script_sha256":digest(HERE/"train.py"),
            "source_calibration_script_sha256":digest(HERE.parent/"train.py")}


def fit_scales(d, sources):
    f, y, b, cal = (d[k] for k in ("f","y","b","prior"))
    out = {}
    for arm, values in sources.items():
        only_early = values[cal]
        ndcg = [float(per_feed_ndcg(f[cal],y[cal],merge(b[cal],only_early,alpha))[1].mean())
                for alpha in GRID]
        out[arm] = {"scale": GRID[int(np.argmax(ndcg))], "grid_ndcg": ndcg}
    return out


def wave_output(d, mask, by_seed, means, calibration, judge):
    f, i, y, base = (d[k][mask] for k in ("f","i","y","b"))
    ref = assess(base,f,i,y,judge)
    result = {"feeds":len(ref["ndcg"]), "candidates":len(f), "incumbent":float(ref["ndcg"].mean()),
              "scores":{}, "primary_vs":{}, "per_seed_fixed":{}}
    scores = {}
    for name, v in means.items():
        delta = v[mask]
        fixed = assess(merge(base,delta,1.),f,i,y,judge)
        w = calibration[name]["scale"]
        calibrated = ref if w == 0 else fixed if w == 1 else assess(merge(base,delta,w),f,i,y,judge)
        scores[name] = {"fixed":fixed, "calibrated":calibrated}
        result["scores"][name] = {stage: {"ndcg":float(s["ndcg"].mean()),"vs_base":compare(s,ref,y)}
                                  for stage,s in scores[name].items()}
        # Independently verify all seed-specific residuals with the unmodified official judge.
        result["per_seed_fixed"][name] = {}
        for seed in SEEDS:
            s = assess(merge(base,by_seed[name][seed][mask],1.),f,i,y,judge)
            result["per_seed_fixed"][name][seed] = dict(ndcg=float(s["ndcg"].mean()),vs_base=compare(s,ref,y))
    for stage in ("fixed","calibrated"):
        result["primary_vs"][stage] = {
            name:compare(scores[PRIMARY][stage],scores[name][stage],y) for name in CONTROLS}
    return result


def evaluate():
    d, verified = inputs()
    by_seed, hashes = predictions(len(d["f"]))
    sources = {arm:(v[42].astype("f8")+v[666])/2 for arm,v in by_seed.items()}
    scales = fit_scales(d,sources)
    t = d["t"]
    print("Independent scales", {arm:x["scale"] for arm,x in scales.items()},flush=True)
    judge = official_scorer()
    waves = {}
    for name, mask in (("early",(t>FIT_END)&(t<=TUNE_END)),("late",t>TUNE_END)):
        w = wave_output(d,mask,by_seed,sources,scales,judge)
        assert w["feeds"] == {"early":2069,"late":4811}[name]
        print(name,w["scores"][PRIMARY],flush=True)
        waves[name] = w
    report = dict(primary=PRIMARY,controls=CONTROLS,grid=GRID,calibration=scales,provenance=verified,
                  input_sha256=hashes,training_provenance=check_receipts(d),
                  independent_tie_fixture=check_tied_surrogate(),
                  independent_checkpoint_replay=check_export(by_seed),waves=waves,
                  beats_incumbent_and_controls_on_both={stage:all(
                      w["scores"][PRIMARY][stage]["vs_base"]["delta"]>0 and
                      all(r["delta"]>0 for r in w["primary_vs"][stage].values())
                      for w in waves.values()) for stage in ("fixed","calibrated")})
    (HERE/"evaluation.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
    return report


if __name__=="__main__":
    evaluate()
