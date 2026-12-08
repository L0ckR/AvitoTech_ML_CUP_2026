"""Hold candidates, labels and the probe fixed while measuring a change of validation anchor."""
import json
from pathlib import Path

import numpy as np
import polars as pl

from .. import evaluate as ev
from ...model_agreement import library
from ...choice_expert.evaluate import prepare, centered, calibration, SEEDS, OOF, R02, FIT_END
from ...cross_category_audience.evaluate import combine
from ...choice_expert.release.second import HERE as choice_dir
from ...exact_covisits.recent import release as visits
from ...slate_kernel_projection.long_comparison import new_pairs
from ...slate_kernel_projection.pairs import source
from experiments.neural_fulltrain_20261117.compare import per_feed_ndcg

HERE = Path(__file__).resolve().parent
OUT = Path('/tmp/avito-retrieved-transfer-audit')
NAMES = ('cal','early','late')
LENGTHS = (51,120)
PROBE_WEIGHT = .5


def score(x,d):
    return per_feed_ndcg(d['f'],d['y'],x)[1]


def class_mix(x, g, a, b):
    """Symmetric exact two-component decomposition when every class is represented."""
    counts = np.bincount(g,minlength=int(g.max())+1)
    ix = np.flatnonzero(counts)
    mu = []
    pr = []
    for sel in (a,b):
        n = np.bincount(g[sel], minlength=len(counts))[ix]
        if np.any(n==0):
            raise ValueError('A stratum has no overlap')
        pr.append(n/n.sum())
        mu.append(np.bincount(g[sel],weights=x[sel],minlength=len(counts))[ix]/n)
    composition = float((pr[1]-pr[0])@((mu[0]+mu[1])*.5))
    conditional = float(((pr[0]+pr[1])*.5)@(mu[1]-mu[0]))
    gap = float(x[b].mean()-x[a].mean())
    assert abs(composition+conditional-gap)<1e-12
    return dict(change=gap,composition=composition,within=conditional)


def swap(b,p,z):
    x,y = p.T
    diff=b[x]-b[y]
    move=diff*(diff+.125*(z[x]-z[y]))<0
    q=b.copy()
    q[x[move]],q[y[move]]=b[y[move]],b[x[move]]
    return q


def main():
    OUT.mkdir(exist_ok=True)
    d=dict(np.load(ev.DATA));ev.validate_groups(d)
    f,i,y,off=(d[k] for k in ('f','i','y','off'))
    keys=pl.DataFrame(dict(feed_id=f,item_id=i))
    n=np.diff(off)
    before=d['t']<=FIT_END
    path=library.WORK/'val.parquet'
    if ev.sha(path)!=json.loads((library.HERE/'val-library.json').read_text())['sha256']:
        raise ValueError('Validation model library changed')
    lib=pl.read_parquet(path)
    assert lib.select(ev.KEY).cast(keys.schema).equals(keys)
    raw, _, actual_rank, actual_anchor=prepare()
    assert raw.select(ev.KEY).cast(keys.schema).equals(keys)
    lg=np.zeros(len(f))
    for seed in SEEDS:
        for mask,file in ((before,OOF/f'oof_nn_seed-{seed}.parquet'),(~before,R02/f'seed-{seed}/validation_predictions.parquet')):
            a=pl.read_parquet(file).sort(ev.KEY)
            assert a.select(ev.KEY).cast(keys.schema).equals(keys.filter(mask))
            lg[mask]+=a['score'].to_numpy().astype(float)
    lg/=len(SEEDS)
    r02=lib['r02'].to_numpy()
    assert np.array_equal(r02[before],actual_rank[before])
    def anchor(rank):
        rows=np.lexsort((rank,f)); orig=np.lexsort((lg,f)); out=np.empty(len(f),'f8')
        out[rows]=lg[orig]+1e-10*(np.arange(len(f))-np.repeat(off[:-1],n))
        return centered(out,off[:-1],n)
    np.testing.assert_allclose(anchor(actual_rank),actual_anchor,rtol=0,atol=1e-12)
    alt_anchor=anchor(r02)
    np.testing.assert_array_equal(alt_anchor[before],actual_anchor[before])
    w=json.loads((choice_dir/'equal-42-666.json').read_text())['weights']['personal_vs_intrinsic']
    cw=json.loads((visits.HERE/'submission.json').read_text())['calibration']
    personal=pl.read_parquet('/tmp/avito-choice-expert/validation-predictions-equal-42-666.parquet').sort(ev.KEY)
    assert personal.select(ev.KEY).cast(keys.schema).equals(keys)
    add=centered(personal['direct'].to_numpy().astype(float)-personal['intrinsic'].to_numpy().astype(float),off[:-1],n)*w['expert']/w['scale']
    vkeys,vold,vnew=visits.arrays('val')
    assert vkeys.cast(keys.schema).equals(keys)
    def rebuild(anc):
        ch=(w['base']*anc+add).astype('f4')
        return visits.apply(ch,vold,vnew,f,cw)
    restored=rebuild(actual_anchor)
    np.testing.assert_array_equal(restored[~before],d['b'][~before])
    counter=d['b'].copy();counter[~before]=rebuild(alt_anchor)[~before]
    p=np.load(ev.kernel.WORK/'pairs.npy');z=source(d)['conditional']
    real=ev.parent_validation(d,json.loads((ev.kernel.HERE/'submission.json').read_text()))
    np.testing.assert_array_equal(swap(d['b'],p,z),real)
    # Pairs depend on the order in the putative parent. Rebuild them on the substituted slates.
    alt=swap(counter,new_pairs(d,counter,p),z)
    np.testing.assert_array_equal(alt[before],real[before])
    oldfit=np.repeat(d['fit'],n)
    diff=personal['direct'].to_numpy().astype(float)-personal['intrinsic'].to_numpy().astype(float)
    def protected(anc):
        ch,wa=calibration(anc,diff,y,f,oldfit,off[:-1],n)
        cov,wb=combine(ch.astype(float),[vold,vnew],y,oldfit,f)
        return cov,dict(choice=wa,co_visits=wb)
    roll,protected_weights=protected(alt_anchor)
    np.testing.assert_array_equal(roll[np.repeat(d['cal'],n)],d['b'][np.repeat(d['cal'],n)])
    # Fit-group OOF scores are not assessed. Preserve them for constructing the parent's pair enumeration.
    roll[before]=d['b'][before]
    all_protected=swap(roll,new_pairs(d,roll,p),z)
    prod_center=centered(lib['r02_source'].to_numpy().astype(float),off[:-1],n)
    prod_b,prod_weights=protected(prod_center)
    frozen_prod=swap(prod_b,new_pairs(d,prod_b,p),z)
    probe_path=ev.PREDICTIONS/'full-retrieval-muon42-domain-all-real-half-64-val.parquet'
    probe=ev.keyed_scores(probe_path,keys)
    # Dose used by this already finished experiment, held fixed on both parents.
    existing=json.loads((ev.HERE/'full-retrieval-muon42-domain-all-64-pair.json').read_text())
    assert existing['shared_weight']==PROBE_WEIGHT
    def mix(b):
        return ev.mixture(b,probe,ev.standardized(b,off),ev.standardized(probe,off),PROBE_WEIGHT)
    sc={k:score(x,d) for k,x in dict(parent=real, r02_order_parent=alt, published_anchor=actual_anchor,
          r02_order_anchor=alt_anchor, r02_avg_logits=lg, r02_production=lib['r02_source'].to_numpy(),
          probe=probe, mixed_actual=mix(real), mixed_r02_order=mix(alt),
          homogeneous_layers_parent=all_protected, probe_with_homogeneous_layers=mix(all_protected),
          same_production_frozen_pipeline=frozen_prod, probe_with_frozen_production=mix(frozen_prod)).items()}
    sc['net_order_gain']=sc['parent']-sc['r02_order_parent']
    sc['probe_gain_actual']=sc['mixed_actual']-sc['parent']
    sc['probe_gain_r02_order']=sc['mixed_r02_order']-sc['r02_order_parent']
    sc['probe_gain_homogeneous_layers']=sc['probe_with_homogeneous_layers']-sc['homogeneous_layers_parent']
    sc['probe_gain_frozen_production']=sc['probe_with_frozen_production']-sc['same_production_frozen_pipeline']
    sc['outer_layer_refit']=sc['r02_order_parent']-sc['homogeneous_layers_parent']
    lens=np.digitize(n,LENGTHS)
    pos=np.add.reduceat(y.astype('i4'),off[:-1]);strata=lens*3+np.minimum(pos,3)-1
    assert pos.min()>=1
    result=dict(dataset=ev.DATA_SHA,reference=ev.PARENT_SHA,probe=ev.sha(probe_path),dose=PROBE_WEIGHT,
                pure_r02_reference='Archived three OOF seeds on cal; same three adapted seeds evaluated chronologically on outer waves.',
                full_layers=dict(choice=w,co_visits=cw),early_layers=protected_weights,
                fixed_source_layers=prod_weights,results={},decomposition={})
    for name in NAMES:
        m=d[name]
        result['results'][name]=dict(feeds=int(m.sum()),scores={k:float(v[m].mean()) for k,v in sc.items()},
                  length_bins=['1–50','51–119','120+'],
                  by_length=[dict(feeds=int((m&(lens==j)).sum()),
                                  secondary_order=float(sc['net_order_gain'][m&(lens==j)].mean())) for j in range(3)])
        for k in ('parent','mixed_actual'):
            col={'parent':'parent','mixed_actual':'blend_real'}[k]
            np.testing.assert_allclose(sc[k][m].mean(),existing['waves'][name]['ndcg'][col],atol=1e-12,rtol=0)
    for name in ('early','late'):
        result['decomposition'][name]={k:class_mix(sc[k],strata,d['cal'],d[name]) for k in (
            'parent','r02_order_parent','r02_production','probe','net_order_gain','probe_gain_actual','probe_gain_r02_order',
            'probe_gain_homogeneous_layers','probe_gain_frozen_production','outer_layer_refit')}
    ev.write_report(HERE/'results.json',result)
    print(json.dumps(result['results'],ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
