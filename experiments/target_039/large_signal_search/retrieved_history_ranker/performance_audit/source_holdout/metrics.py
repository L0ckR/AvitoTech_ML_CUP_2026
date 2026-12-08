"""Score four frozen graph pools with official pessimistic ties on the same original train labels."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from ... import evaluate as ev
from .compact import HERE, WORK, TRUTH, ROSTER

NAMES=('lastpool_200','meanpool_200','lastpool_512','meanpool_512')
PAIRS=((2,0),(3,1),(1,0),(3,2))
B=10_000


def means(d,x):
    return {k:float(a['ndcg'][d].mean()) for k,a in zip(NAMES,x,strict=True)}


def compare(x,mask,buyers,y):
    u,owner=np.unique(buyers[mask],return_inverse=True)
    ns=np.bincount(owner)
    dif=np.stack([(x[i]['ndcg']-x[j]['ndcg'])[mask] for i,j in PAIRS],axis=1)
    sums=np.stack([np.bincount(owner,weights=delta) for delta in dif.T],axis=1)
    rng=np.random.default_rng(751)
    sim=np.empty((B,len(PAIRS)))
    for lo in range(0,B,96):
        m=min(96,B-lo)
        drawn=rng.integers(len(u),size=(m,len(u)))
        sim[lo:lo+m]=sums[drawn].sum(1)/ns[drawn].sum(1)[:,None]
    out={}
    for k,(i,j) in enumerate(PAIRS):
        top1=y[x[i]['top']][mask];top0=y[x[j]['top']][mask]
        out[f'{NAMES[i]}_vs_{NAMES[j]}']=dict(delta=float(dif[:,k].mean()),ci95=np.quantile(sim[:,k],[.025,.975]).tolist(),
            top1_helped=int(np.sum(top1>top0)),top1_hurt=int(np.sum(top1<top0)),top1_changed=int(np.sum(x[i]['top'][mask]!=x[j]['top'][mask])))
    return out


def main():
    rs=json.loads((HERE/'roster.json').read_text())
    pack=json.loads((HERE/'compact.json').read_text())
    if ev.sha(TRUTH)!=pack['truth_sha'] or ev.sha(ROSTER)!=pack['roster_sha'] or pack['roster_sha']!=rs['roster_npz_sha256']:
        raise ValueError('Prediction truth or roster changed')
    with np.load(ROSTER) as f:r=dict(f)
    with np.load(TRUTH) as a:d=dict(a)
    keys=pl.DataFrame(dict(feed_id=d['f'],item_id=d['i'],y=d['y'])).sort(ev.KEY)
    scores=pl.read_parquet(WORK/'scores.parquet').sort(ev.KEY)
    if not keys.select(ev.KEY).equals(scores.select(ev.KEY)) or keys.select(ev.KEY).is_duplicated().any():
        raise ValueError('The prediction/target keys differ')
    f,i,y=(keys[a].to_numpy() for a in ('feed_id','item_id','y'))
    ix=np.argsort(r['feed_id'],kind='stable')
    off=np.r_[0,np.cumsum(r['size'][ix],dtype=np.int64)]
    np.testing.assert_array_equal(r['feed_id'][ix],f[off[:-1]])
    uid=r['user_id'][ix];p=r['p_random'][ix];n=r['size'][ix];valid=r['reliable'][ix]
    groups=dict(all=np.ones(len(ix),dtype=bool),reliable=valid,primary=valid&(p>=.5),strict=valid&(p>=.8))
    np.testing.assert_array_equal(groups['primary'],r['primary'][ix])
    em_path=WORK/'detector-em-users.npy'
    overlap=json.loads((HERE/'detector-overlap.json').read_text())['EM_known_buyer_exclusion']
    if ev.sha(em_path)!=overlap['sha256']:
        raise ValueError('Mixture-buyer exclusion file changed')
    excluded=np.load(em_path,allow_pickle=False)
    if excluded.ndim!=1 or len(np.unique(excluded))!=20:
        raise ValueError('Wrong position-only mixture buyer count')
    outside=~np.isin(uid,excluded)
    groups.update(primary_no_detector_buyers=groups['primary']&outside,strict_no_detector_buyers=groups['strict']&outside)
    if groups['primary_no_detector_buyers'].sum()!=319 or groups['strict_no_detector_buyers'].sum()!=112:
        raise ValueError('EM overlap counts differ')
    judge=ev.official_scorer()
    models=[ev.assess(scores[k].to_numpy(),f,i,y,judge) for k in NAMES]
    reports={}
    for name,mask in groups.items():
        out=dict(feeds=int(mask.sum()),buyers=len(np.unique(uid[mask])),rows=int(sum(n[mask])),
                 positives=int(sum(r['positives'][ix][mask])),ndcg=means(mask,models),
                 comparisons=compare(models,mask,uid,y))
        length={}
        for low,high in ((1,49),(50,79),(80,119),(120,199),(200,int(n.max()))):
            take=mask&(n>=low)&(n<=high)
            if take.any():
                length[f'{low}-{high}']=dict(feeds=int(take.sum()),buyers=len(np.unique(uid[take])),ndcg=means(take,models))
        out['lengths']=length
        # Use the official implementation separately on both gates as well as on the complete pool.
        if name in ('primary','strict'):
            keep=np.repeat(mask,n)
            for k,entry in zip(NAMES,models,strict=True):
                direct=judge(pl.DataFrame(dict(feed_id=f[keep],score=scores[k].to_numpy()[keep],target=y[keep])))
                np.testing.assert_allclose(direct['ndcg'],entry['ndcg'][mask].mean(),rtol=0,atol=1e-12)
        reports[name]=out
    result=dict(protocol_sha=ev.sha(HERE/'protocol.md'),roster_sha=pack['roster_sha'],compact_sha=pack['compact_sha'],
                score_file_sha=ev.sha(WORK/'scores.parquet'),score_receipt_sha=ev.sha(WORK/'score.json'),
                out=reports,weighting='Mean full NDCG per feed; 95% paired by known buyer, 10000 draws. No public parent.',
                official_scorer_checked=['all','primary','strict'])
    ev.write_report(HERE/'results.json',result)
    for s in groups:
        print(s, reports[s]['feeds'],reports[s]['ndcg'],reports[s]['comparisons']['meanpool_512_vs_meanpool_200'],flush=True)


if __name__=='__main__':main()
