"""Transfer observed random-slate choices of other buyers above the frozen graph expectation."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from .. import evaluate as ev, seed_pool
from ..grouped_adaptation import progress
from ..weight_average import after_fullft as ref, evaluate as study


HERE = Path(__file__).resolve().parent


def probability(raw, off, temperature):
    maximum = np.maximum.reduceat(raw,off[:-1])
    exp = np.exp((raw - np.repeat(maximum,np.diff(off)))/temperature)
    return exp / np.repeat(np.add.reduceat(exp,off[:-1]),np.diff(off))


def sum_by(key, value):
    order = np.argsort(key,kind="stable")
    ids, starts = np.unique(key[order],return_index=True)
    return ids, np.add.reduceat(value[order],starts,axis=0)


def lookup(key, table):
    ids, counts = table
    j = np.searchsorted(ids,key)
    match = (j < len(ids)) & (ids[np.minimum(j,len(ids)-1)] == key)
    result = np.zeros((len(key),counts.shape[1]),dtype=np.float64)
    result[match] = counts[j[match]]
    return result


def joint(item, user):
    return (item.astype(np.int64) << 32) | user.astype(np.uint32)


def train(raw, labels, items, feeds, users, off, selected):
    selected = selected & (users > 0)
    rows = np.repeat(selected,np.diff(off))
    sizes = np.diff(off)[selected]
    edges = np.r_[0,sizes.cumsum()]
    target = labels[rows].astype(float)
    pos = np.add.reduceat(target,edges[:-1])
    if (pos <= 0).any():
        raise ValueError("Expected observed choices")
    target /= np.repeat(pos,sizes)
    raw = raw[rows].astype(float)
    loss = lambda t: -np.sum(target * np.log(probability(raw,edges,t))) / len(sizes)
    opt = minimize_scalar(loss,bounds=(.2,4.),method="bounded")
    if not opt.success:
        raise ValueError("Temperature fit failed")
    expected = probability(raw,edges,opt.x)
    null = np.zeros_like(target)
    for start,end,f,k in zip(edges[:-1],edges[1:],feeds[selected],pos.astype(int),strict=True):
        rng = np.random.default_rng([711, int(f)])
        selected_rows = rng.choice(end-start,k,replace=False,p=expected[start:end])
        null[start+selected_rows] = 1./k
    counts = np.column_stack((target,expected,null,np.ones_like(target)))
    valid = items[rows]>0
    item,user = items[rows][valid],np.repeat(users[selected],sizes)[valid]
    record = dict(fit_feeds=len(sizes),fit_rows=int(rows.sum()),temperature=float(opt.x),
                  mean_choice_loss=float(opt.fun),individual_positives=int(pos.sum()))
    return sum_by(item,counts[valid]),sum_by(joint(item,user),counts[valid]),record


def apply(base, items, users, off, evidence):
    all_items, ownership, _ = evidence
    stats = lookup(items,all_items) - lookup(joint(items,np.repeat(users,np.diff(off))),ownership)
    if stats.min() < -1e-8:
        raise ValueError("Invalid leave-buyer-out totals")
    actual,expected,placebo,exposures = np.maximum(stats,0).T
    n = np.diff(off)
    mu = np.add.reduceat(base.astype(float),off[:-1])/n
    sd = np.sqrt(np.add.reduceat((base-np.repeat(mu,n))**2,off[:-1])/n)
    logits = {}
    for name,mass in (("real",actual),("placebo",placebo)):
        logits[name] = (base+np.repeat(sd,n)*(np.log1p(mass)-np.log1p(expected))).astype("f4")
        np.testing.assert_array_equal(logits[name][exposures<.5],base[exposures<.5])
    return logits, exposures, actual


def main():
    keys,off = seed_pool.canonical("val")
    with np.load(ev.DATA) as packed:
        d = dict(packed)
    ev.validate_groups(d)
    with np.load(ev.kernel.VAL) as axis:
        users = axis["uid"]
        feeds = axis["feed"]
    np.testing.assert_array_equal(feeds,d["f"][off[:-1]])
    base = ev.parent_validation(d,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    issued,ext,rows,prior = ref.fullft_external(keys,d,base)
    raw,receipt = progress.endpoints("val",200,keys)
    raw = study.raw_model(raw,"last","pool",off)
    tim = d["t"][off[:-1]]
    fit = (tim<=1790110848) & ~np.isin(users,users[ext & (users>0)])
    if fit.sum()!=7533 or tim[fit].max()>=tim[ext].min():
        raise ValueError("Wrong historical source")
    table = train(raw,d["y"],d["i"],feeds,users,off,fit)
    hold_off = np.r_[0,np.diff(off)[ext].cumsum()]
    scored,exposures,wins = apply(issued,d["i"][rows],users[ext],hold_off,table)
    source_rows = np.repeat(fit,np.diff(off))
    past_positives = np.unique(d["i"][source_rows & (d["i"]>0) & (d["y"]==1)])
    judge = ev.official_scorer()
    waves = {}
    for w in ("early","late"):
        take = np.repeat(d[w][ext],np.diff(hold_off))
        f,i,y = (d[k][rows][take] for k in ("f","i","y"))
        actual = {k:ev.assess(s[take],f,i,y,judge) for k,s in dict(issued=issued,**scored).items()}
        values = {k:s["summary"]["ndcg"] for k,s in actual.items()}
        np.testing.assert_allclose(values["issued"],prior["waves"][w]["candidate"],rtol=0,atol=1e-12)
        support = exposures[take]>.5
        earlier_win = wins[take]>0
        reachable = np.isin(i,past_positives) & (y==1)
        promoted = issued[take].astype(float)+reachable*(1.+float(np.ptp(issued[take])))
        ceiling = ev.assess(promoted,f,i,y,judge)["summary"]["ndcg"]-values["issued"]
        waves[w] = dict(scores=values,supported_rows=int(support.sum()),supported_positives=int(y[support].sum()),
                        rows_with_past_choice=int(earlier_win.sum()),positives_with_past_choice=int(y[earlier_win].sum()),
                        positives_chosen_before_including_anonymous=int(reachable.sum()),
                        maximum_gain_promoting_only_previously_chosen_positives=ceiling,
                        vs_issued=ev.compare(actual["real"],actual["issued"],y),
                        vs_control=ev.compare(actual["real"],actual["placebo"],y))
    res = dict(train=table[2],graph_scores_sha=receipt["sha256"],baseline_sha=ref.ISSUED_FT,
               protocol_sha=ev.sha(HERE/"protocol.md"),waves=waves,
               eligible=all(v[k]["delta"]>0 for v in waves.values() for k in ("vs_issued","vs_control")))
    ev.write_report(HERE/"validation.json",res)
    print(json.dumps(res,indent=2),flush=True)
    return res


if __name__=="__main__":
    main()
