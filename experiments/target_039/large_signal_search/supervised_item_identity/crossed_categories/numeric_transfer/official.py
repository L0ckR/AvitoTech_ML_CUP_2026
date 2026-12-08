"""Apply fixed cross-category numeric corrections and check their full-slate transfer."""
import argparse
import json

import numpy as np
import polars as pl

from .fit import HERE,OUT,SAME
from ...crossed_context.fields import features
from ...crossed_context import evaluate as judge
from ...crossed_context.run import index_of
from ....sequential_transducer.data import Shard,parts
from ...evaluate import fit_weight


def export(split):
    names=['personal','sham','ordinary','no_f3','same_only']
    ids,ref,num=(np.load(SAME/(k+'.npy'),mmap_mode='r') for k in ('ref-ids','ref-mean','ref-n'))
    with np.load(OUT/'weights.npz') as z:B=np.column_stack([z[k] for k in names])
    tables=[]
    for k in parts(split):
        sh=Shard(split,k);n=np.repeat(sh.size,sh.size);f=features(sh.x,sh.rank2.astype('f4')/(2*n[:,None]),n)
        j,valid=index_of(ids,sh.iid);assert valid.all();count=num[j];v=((f-ref[j])@B)*(count/(count+5.))[:,None]
        assert np.isfinite(v).all() and not np.any(v[count==0]!=0)
        tables.append(pl.DataFrame(dict(feed_id=np.repeat(sh.feed,sh.size),item_id=sh.iid,n=count,**{a:v[:,i].astype('f4') for i,a in enumerate(names)})))
    table=pl.concat(tables).sort(judge.KEYS);assert not table.select(judge.KEYS).is_duplicated().any()
    path=OUT/f'values-{split}.parquet';tmp=path.with_suffix('.writing');table.write_parquet(tmp);tmp.replace(path);return path


def evaluate():
    file=export('val');report=judge.evaluate(file,HERE/'official.json');d,_=judge.inputs();f,i,y,t,b,cal=[d[k] for k in ('f','i','y','t','b','prior')];scale=max(report['calibration']['real_rms'],1e-8)
    v=pl.read_parquet(file);fields={k:v[k].to_numpy().astype('f8') for k in ('personal','no_f3','same_only')};anchor=report['calibration']['models']['real']['weight'];scores={};coef={}
    for k,a in fields.items():
        scores[k],coef[k]=fit_weight(b,a/scale,d);scores[k+'_fixed']=judge.merge(b,a/scale,anchor)
    oracle=judge.official_scorer();report['extra_calibration']=coef
    for tag,sel in [('early',(t>judge.FIT_END)&(t<=judge.TUNE_END)),('late',t>judge.TUNE_END)]:
        stats={k:judge.assess(z[sel],f[sel],i[sel],y[sel],oracle) for k,z in scores.items()};base=judge.assess(b[sel],f[sel],i[sel],y[sel],oracle)
        w=report['waves'][tag];np.testing.assert_allclose(w['ndcg']['real'],stats['personal']['ndcg'].mean(),rtol=0,atol=1e-12)
        w['ablation']= {k:{'ndcg':float(stats[k]['ndcg'].mean()),'vs_base':judge.compare(stats[k],base,y[sel]),'real_vs_model':judge.compare(stats['personal'],stats[k],y[sel])} for k in ('no_f3','same_only','no_f3_fixed','same_only_fixed')}
        print(tag,'joint and f3',w['ndcg']['real'],{k:v['real_vs_model']['delta'] for k,v in w['ablation'].items()},flush=True)
    # Document the smallest positive point of the original grid and the weight learned
    # on the independent older 5,006 feeds. Neither can be chosen on the two outer waves.
    older=report['descriptive_calibration']['fit_5006']
    specs={'first_positive_grid':(judge.GRID[1],scale),'older_calibration':(older['models']['real']['weight'],max(older['real_rms'],1e-8))}
    sensitivity={}
    for label,(weight,rms) in specs.items():
        fixed=judge.merge(b,fields['personal']/rms,weight);result={}
        for tag,sel in [('early',(t>judge.FIT_END)&(t<=judge.TUNE_END)),('late',t>judge.TUNE_END)]:
            anchor=judge.assess(b[sel],f[sel],i[sel],y[sel],oracle)
            changed=judge.assess(fixed[sel],f[sel],i[sel],y[sel],oracle)
            result[tag]=judge.compare(changed,anchor,y[sel]);result[tag]['ndcg']=float(changed['ndcg'].mean())
        sensitivity[label]=dict(weight=weight,rms=rms,waves=result)
    report['sensitivity']=sensitivity
    report['raw_replay']=judge.audit_raw_scores('val',file,OUT/'weights.npz');judge.save(HERE/'official.json',report)


def release():
    report=json.loads((HERE/'official.json').read_text());assert judge.digest(OUT/'values-val.parquet')==report['score_file_sha256']
    base=pl.read_parquet(judge.INCUMBENT).sort(judge.KEYS); current=json.loads((judge.PUBLIC_DIR/'public-result.json').read_text());assert judge.digest(judge.INCUMBENT)==current['local_sha256']
    path=export('test');v,num=judge.load_scores(path,base.select(judge.KEYS));rep=judge.audit_raw_scores('test',path,OUT/'weights.npz')
    assert all(rep[k]==report['raw_replay'][k] for k in ('weights_sha256','reference_sha256'))
    params=report['calibration'];weight=params['models']['real']['weight'];file=HERE/'submission-joint-crossed-numeric.parquet';rec=judge.assemble(base,v['personal'],num,weight,params['real_rms'],judge.TEMPLATE,file)
    rec.update(weight=weight,public_reference=current['public_ndcg'],validation_sha256=judge.digest(HERE/'official.json'),test_scores_sha256=judge.digest(path),test_replay=rep,submitted=False);judge.save(file.with_suffix('.json'),rec);print(rec,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--release',action='store_true');args=parser.parse_args()
    if args.release: release()
    else:evaluate()
