"""Check the independently older calibration at equal perturbation and export its reserve."""
import argparse
import json

import numpy as np
import polars as pl
from .fit import HERE,OUT
from .official import export,judge
from ....choice_expert.evaluate import BINS, transfer, components


def check():
    j=json.loads((HERE/'official.json').read_text());d,_=judge.inputs()
    prior=j['descriptive_calibration']['fit_5006'];alpha=prior['models']['real']['weight'];rms=prior['real_rms'];assert alpha==1/32
    val=pl.read_parquet(OUT/'values-val.parquet');expected=pl.DataFrame(dict(feed_id=d['f'],item_id=d['i']));assert val.select(judge.KEYS).cast(expected.schema).equals(expected)
    with np.load(judge.CROSS) as z:earlier=z['train_mask'];older_base=z['baseline']
    assert np.unique(d['f'][earlier]).size==5006 and d['t'][earlier].max()<d['t'][d['prior']].min()
    n=val['n'].to_numpy();mask=earlier&(n>0);b=d['b'];f,i,y,t=[d[k] for k in ('f','i','y','t')]
    real=val['personal'].to_numpy().astype('f8');np.testing.assert_allclose(np.sqrt(np.square(real[mask]).mean()),rms,rtol=0,atol=1e-13)
    names=['personal','sham','ordinary','no_f3','same_only'];s={'base':b};scale={}
    for name in names:
        field=val[name].to_numpy().astype('f8');scale[name]=float(np.sqrt(np.square(field[mask]).mean()));s[name]=judge.merge(b,field/rms,alpha);s[name+'_equal_rms']=judge.merge(b,field/max(scale[name],1e-8),alpha)
    oracle=judge.official_scorer();out={}
    bins=json.loads(BINS.read_text())['bins'];assert sum(a['public'] for a in bins)==8580
    for name,sel in [('cal2524',d['prior']),('early',(t>judge.FIT_END)&(t<=judge.TUNE_END)),('late',t>judge.TUNE_END)]:
        stats={k:judge.assess(v[sel],f[sel],i[sel],y[sel],oracle) for k,v in s.items()};out[name]={}
        starts,sizes=components(f[sel]);target=y[sel]>0;oldrank=stats['base']['rank']
        for k,v in stats.items():
            rank=v['rank'];changed=(rank<=10)!=(oldrank<=10);contrib=v['ndcg']-stats['base']['ndcg']
            out[name][k]=dict(ndcg=float(v['ndcg'].mean()),real_vs=judge.compare(stats['personal'],v,y[sel]),vs_base=judge.compare(v,stats['base'],y[sel]),
                top10_set_changed_feeds=int(np.add.reduceat(changed.astype('i4'),starts).astype(bool).sum()),
                positives_enter_top10=int((target&(oldrank>10)&(rank<=10)).sum()),positives_leave_top10=int((target&(oldrank<=10)&(rank>10)).sum()),
                public_length_weighted_delta=transfer(contrib,sizes,bins))
        if name in ('early','late'):np.testing.assert_allclose(out[name]['personal']['vs_base']['delta'],j['sensitivity']['older_calibration']['waves'][name]['delta'],rtol=0,atol=1e-12)
    result=dict(official_sha256=judge.digest(HERE/'official.json'),weight=alpha,primary_weight_2524=j['calibration']['models']['real']['weight'],scale_from_5006=scale,waves=out,public_bins_sha256=judge.digest(BINS),public_bins_file=str(BINS),assumed_public_feeds=8580)
    judge.save(HERE/'reserve-validation.json',result)
    print({k:{c:round(v[c]['real_vs']['delta'],7) for c in ('base','sham','sham_equal_rms','ordinary','ordinary_equal_rms','same_only_equal_rms','no_f3_equal_rms')} for k,v in out.items()},flush=True)


def release():
    j=json.loads((HERE/'official.json').read_text());r=json.loads((HERE/'reserve-validation.json').read_text());assert judge.digest(HERE/'official.json')==r['official_sha256']
    public=json.loads((judge.PUBLIC_DIR/'public-result.json').read_text());assert judge.digest(judge.INCUMBENT)==public['local_sha256']
    base=pl.read_parquet(judge.INCUMBENT).sort(judge.KEYS);path=export('test');v,n=judge.load_scores(path,base.select(judge.KEYS));test=judge.audit_raw_scores('test',path,OUT/'weights.npz')
    assert all(test[k]==j['raw_replay'][k] for k in ('weights_sha256','reference_sha256'))
    alpha=r['weight'];rms=r['scale_from_5006']['personal'];assert j['sensitivity']['older_calibration']['weight']==alpha and all(r['waves'][k]['personal']['vs_base']['delta']>0 for k in ('early','late'))
    fn=HERE/'submission-joint-crossed-numeric-older-calibration.parquet';rec=judge.assemble(base,v['personal'],n,alpha,rms,judge.TEMPLATE,fn)
    rec.update(weight=alpha,rms=rms,calibrated_on=5006,primary_weight_2524=j['calibration']['models']['real']['weight'],kind='secondary older-calibration reserve',validation_sha256=judge.digest(HERE/'reserve-validation.json'),official_sha256=r['official_sha256'],test_sha256=judge.digest(path),test_replay=test,template_sha256=judge.digest(judge.TEMPLATE),public_reference=public['public_ndcg'],public_reference_sha256=public['local_sha256'],submitted=False)
    judge.save(fn.with_suffix('.json'),rec);print(rec,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release',action='store_true');p.add_argument('--build',action='store_true');a=p.parse_args()
    if a.build:check();release()
    elif a.release:release()
    else:check()
