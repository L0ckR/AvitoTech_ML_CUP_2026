"""Fit one frozen FDX readout jointly to official clicks and independently held buyers' donor ranks."""
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from scipy.special import ndtri

from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout import ridge
from ..dec05_gradient.select import buyer_fold
from ..fdx_pilot import blend, verify
from ..fdx_pilot.adapt import temporal_split

OUT = HOST / "dec05_external_joint"
BASE = HOST / "dec05_gradient/e125"
DONORS = HOST / "dec04_token_distill"
ARMS = ("clicks", "self", "donor", "shuffled")
EXTERNAL_RELATIVE_MASS = .5
TRANSFER = .25


def softmax(logits, n):
    off = n.cumsum()-n
    exp = np.exp(logits-np.repeat(np.maximum.reduceat(logits, off), n))
    return exp / np.repeat(np.add.reduceat(exp, off), n)


def targets(fdx, table, n, g):
    receipt = json.loads((DONORS/"holdout.json").read_text())
    path = DONORS/"donors.npy"
    if ridge.digest(path) != receipt["donor_sha256"]:
        raise ValueError("Donor inputs changed")
    external = np.load(path).mean(1)
    if external.shape != fdx.shape:
        raise ValueError("Donor alignment differs")
    own = ndtri(np.clip((blend.midrank(fdx, g)-.5) / n[g], 1e-5, 1-1e-5))
    delta = (external-own).astype("f4")
    off = n.cumsum()-n
    centered = fdx - (np.add.reduceat(fdx,off)/n)[g]
    scale = np.sqrt(np.add.reduceat(centered**2,off)/n).clip(.05, 5.)[g]
    cats = np.load(blend.FLAT/"test/cand_category_id.npy").astype("i4")
    group = g.astype("i8") * (int(cats.max())+1) + cats
    # The donor disagreement is reassigned only among candidates in the same category and feed.
    rng = np.random.default_rng(591202)
    stable = np.argsort(group, kind="stable")
    random = np.lexsort((rng.random(len(g)), group))
    shuffled = np.empty_like(delta)
    shuffled[stable] = delta[random]
    with np.load(DONORS/"test-buyer-partition.npz") as sp:
        np.testing.assert_array_equal(table["feed_id"].to_numpy(), sp["feed_id"])
        keep = sp["train"].copy()
    return {k:softmax(v.astype("f4"),n) for k,v in (
        ("self",fdx),("donor",fdx+scale*delta),("shuffled",fdx+scale*shuffled))}, keep


def combine_stats(val_stats, ext, arm):
    h, g, n = val_stats
    if arm != "clicks":
        eh, eg, en = ext[arm]
        mass = EXTERNAL_RELATIVE_MASS * n / en
        h, g = h + mass*eh, g + mass*eg
    w = ridge.fit((h,g,n),len(g),3.)
    norm = float(np.sqrt(max(w@h@w/n, 0.)))
    return w * min(1., .10 / max(norm, 1e-9))


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    val, raw, x = ridge.arrays("val",rank_conditional=False)
    test, raw_test, xt = ridge.arrays("test",rank_conditional=False)
    _, off, n, g = layout("val")
    _, _, nt, gt = layout("test")
    u, f = (val[k].to_numpy() for k in ("user_id","feed_id"))
    ut, ft = (test[k].to_numpy() for k in ("user_id","feed_id"))
    target, known = targets(raw_test,test,nt,gt)
    if np.isin(ut[known],u[u>0]).any():
        raise ValueError("Validation buyer was used as target-domain teacher")
    vf, tf = buyer_fold(u,f,5), buyer_fold(ut,ft,5)
    y = np.load(blend.FLAT/"val/cand_target.npy")
    _, early_fit, waves = temporal_split()
    fit_mask = np.isin(np.arange(len(n)),early_fit)
    allowed = ~np.isin(u,ut[ut>0])
    keys=np.column_stack((f[g], np.load(blend.FLAT/"val/cand_item_id.npy")))
    frame=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT),val,g,keys)
    scorer, signature=validation.organizer_scorer(C/"baseline.zip")
    # Store each partition's sufficient statistics so the matched test buyer can be left out cheaply.
    ext = []
    for k in range(5):
        used = known & (tf==k)
        base_h, _, active = ridge.fisher(xt,raw_test,target["self"],nt,used)
        rr=used[gt]
        # Unit mass per slate. All arms have the same Hessian around the original FDX logits.
        ext.append({arm:(base_h, xt[rr].T@(q[rr]-target["self"][rr]),active) for arm,q in target.items()})
    def included(parts):
        return {arm:tuple(sum(p[arm][i] for p in parts) for i in range(3)) for arm in target}
    complete = included(ext)
    source = lambda mask: ridge.fisher(x,raw,y,n,mask)
    vs = [source(allowed & (vf==k)) for k in range(5)]
    def summed(parts):
        return tuple(sum(s[i] for s in parts) for i in range(3))
    early_stats = source(fit_mask)
    test_stats = summed(vs)
    oof = {a:np.empty_like(raw) for a in ARMS}
    forward, test_logits = {}, np.empty_like(raw_test)
    for a in ARMS:
        w=combine_stats(early_stats,complete,a)
        forward[a] = raw + x@w
        for k in range(5):
            mask=vf==k
            w=combine_stats(summed(vs[:k]+vs[k+1:]),complete,a)
            oof[a][mask[g]]=raw[mask[g]]+x[mask[g]]@w
            if a=="donor":
                w=combine_stats(test_stats,included(ext[:k]+ext[k+1:]),a)
                tr=tf[gt]==k
                test_logits[tr]=raw_test[tr]+xt[tr]@w
    result=dict(official=signature, donor_training_slates=int(known.sum()), relative_mass=EXTERNAL_RELATIVE_MASS,
                transfer=TRANSFER, coordinates=116, ridge=3., trust=.10, scores={},
                scope="Historical full FDX. Donor probabilities used on other test buyers. No test click labels.")
    base_z=ridge.zscore(raw,n)
    for stage, arms, mask in (("oof",oof,np.ones(len(n),bool)),("temporal",forward,waves["late"])):
        base=ridge.zscore(np.load(BASE/f"historical-{stage}.npy"),n)
        rows=mask[g]
        selected=frame.select("feed_id","target").filter(rows)
        def metric(values):
            per=ndcg_per_feed(values,y,off,n)[mask]
            official=float(scorer(selected.with_columns(pl.Series("score",values[rows])))["ndcg"])
            np.testing.assert_allclose(per.mean(),official,atol=1e-10,rtol=0)
            return per,official
        ref,_=metric(base)
        block,pure,mixed={},{},{}
        for a,v in arms.items():
            pure[a],praw=metric(v)
            applied=(base+TRANSFER*(ridge.zscore(v,n)-base_z)).astype("f4")
            mixed[a],pmix=metric(applied)
            block[a]=dict(single=praw,ensemble=pmix,ensemble_vs_anchor=blend.pair(mixed[a],ref,u[mask],f[mask]))
            if a=="donor":
                np.save(OUT/f"{stage}.npy",applied)
        block["donor_vs_control"]={a:{"single":blend.pair(pure["donor"],pure[a],u[mask],f[mask]),
                                        "ensemble":blend.pair(mixed["donor"],mixed[a],u[mask],f[mask])}
                                    for a in ("clicks","self","shuffled")}
        result["scores"][stage]=block
    base=ridge.zscore(np.load(BASE/"historical-test.npy"),nt)
    final=(base+TRANSFER*(ridge.zscore(test_logits,nt)-ridge.zscore(raw_test,nt))).astype("f4")
    test_keys=np.column_stack((ft[gt],np.load(blend.FLAT/"test/cand_item_id.npy")))
    result["submission"]=blend.serialize_submission(OUT/"submission.parquet",final,test_keys,blend.TEMPLATE)
    (OUT/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(result["scores"]["oof"]["donor"],result["scores"]["temporal"]["donor"],flush=True)


if __name__=="__main__":
    main()
