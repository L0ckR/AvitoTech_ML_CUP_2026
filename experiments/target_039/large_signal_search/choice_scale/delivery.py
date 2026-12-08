"""Build a full test file only after the predeclared new-vs-repeat and new-vs-original comparisons pass."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from evaluate import write_submission
from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from ..choice_expert.release import submit as predecessor
from .evaluate import HERE, WORK, KEYS, SEEDS, expert, original, personal, seed_path

OUT=HERE/'submission-choice-new-384-42-666.parquet'


def test_sources():
    verified=json.loads((predecessor.HERE/'test-input-audit.json').read_text())
    accepted=json.loads((predecessor.GATE/'public-result.json').read_text())
    current=predecessor.ROOT/accepted['local_artifact'];template=predecessor.TEMPLATE
    assert digest(template)==verified['template_sha256'] and digest(current)==verified['incumbent_sha256']==accepted['local_sha256']
    official=pl.read_parquet(template)
    assert official.schema==predecessor.SCHEMA
    keys=official.select(KEYS).sort(KEYS);ff,ii=[keys[k].to_numpy() for k in KEYS]
    assert len(keys)==2904806 and not keys.is_duplicated().any() and keys['feed_id'].n_unique()==28595
    base=pl.read_parquet(current).sort(KEYS)
    assert base.schema==predecessor.SCHEMA and base.select(KEYS).equals(keys)
    ranks=base['score'].to_numpy();np.testing.assert_array_equal(ranks,ordinal(ff,ii,ranks))
    sources=[]
    for seed in (42,666,2026):
        path=predecessor.R02/f'seed-{seed}/submission.parquet'
        assert digest(path)==verified['original_r02_test_sha256'][str(seed)]
        pred=pl.read_parquet(path).sort(KEYS)
        assert pred.schema==predecessor.SCHEMA and pred.select(KEYS).equals(keys) and pred['score'].is_finite().all()
        sources.append(pred['score'].to_numpy().astype(float))
    native=np.mean(sources,axis=0);st,sz=original.components(ff)
    by_incumbent=np.lexsort((ranks,ff));by_native=np.lexsort((native,ff))
    anchor=np.empty(len(ranks),float);anchor[by_incumbent]=native[by_native]+1e-10*(np.arange(len(ff))-np.repeat(st,sz))
    np.testing.assert_array_equal(ordinal(ff,ii,anchor),ranks)
    return keys,original.centered(anchor,st,sz),st,sz,native,ranks,verified


def deliver(output=OUT):
    report_path=HERE/'validation.json';report=json.loads(report_path.read_text())
    assert report['fit_feeds']==7533 and report['fit_rows']==726714 and report['release_supported'] is True
    for wave in ('early','late'):
        for alt in ('original','repeat'):
            assert report['waves'][wave]['comparisons']['new-equal_vs_'+alt+'-equal']['delta_ndcg']>0
    assert report['protocol_sha256']==digest(HERE/'protocol.md') and report['evaluate_sha256']==digest(HERE/'evaluate.py')
    assert report['calibration_and_metrics_sha256']==digest(Path(original.__file__))
    for family in ('original','new','repeat'):
        for seed in SEEDS:
            assert digest(seed_path(family,seed))==report['input_sha256'][f'{family}-{seed}']
    keys,anchor,st,sz,native,incumbent,verified=test_sources();ff,ii=[keys[k].to_numpy() for k in KEYS]
    test_inputs={};parts=[]
    for seed in SEEDS:
        assert digest(WORK/f'new-{seed}.pt')==report['training']['arms'][f'new-{seed}']['checkpoint_sha256']
        table,test_inputs[str(seed)]=expert(seed_path('new',seed,'test'),keys);parts.append(table)
    s=personal(parts);w=report['weights']['new-equal'];score=(w['base']*anchor+w['expert']*(original.centered(s,st,sz)/w['scale'])).astype('f4')
    # Recompute ranks and logits directly inside every individual feed without relying on global sorting.
    replay=np.empty_like(score)
    for start,n in zip(st,sz):
        sl=slice(start,start+n);native_sorted=np.sort(native[sl])+1e-10*np.arange(n);a=native_sorted[incumbent[sl].astype(int)-1];v=s[sl]
        replay[sl]=(w['base']*(a-a.mean())+w['expert']*(v-v.mean())/w['scale']).astype('f4')
    np.testing.assert_allclose(score,replay,rtol=0,atol=5e-7)
    ranked=ordinal(ff,ii,score);np.testing.assert_array_equal(ordinal(ff,ii,replay),ranked)
    assert np.isfinite(score).all();template=predecessor.TEMPLATE
    with TemporaryDirectory(dir=output.parent) as temp:
        stage=Path(temp)/output.name
        write_submission(keys.with_columns(pl.Series('score',score)),template,stage)
        actual=pl.read_parquet(stage);assert actual.schema==predecessor.SCHEMA and actual.select(KEYS).equals(pl.read_parquet(template,columns=KEYS))
        np.testing.assert_array_equal(actual.sort(KEYS)['score'].to_numpy(),score)
        if output.exists():assert digest(stage)==digest(output)
        else:stage.replace(output)
    change=ranked!=incumbent
    audit={'weights':w,'fit_feeds':report['fit_feeds'],'validation_sha256':digest(report_path),'template_inputs':verified,'test_sha256':test_inputs,
           'source_protocol_sha256':report['protocol_sha256'],'test_rows':len(score),'test_feeds':len(sz),'changed_candidates_vs_confirmed_public':int(change.sum()),
           'changed_top1_vs_confirmed_public':int((change&(ranked==np.repeat(sz,sz))).sum()),'tied_candidate_surplus':sum(n-len(np.unique(score[k:k+n])) for k,n in zip(st.tolist(),sz.tolist())),
           'independent_rank_replay':'passed','template_materialization':'passed','output':str(output.resolve()),'sha256':digest(output),'bytes':output.stat().st_size}
    (HERE/'delivery.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args();deliver(args.output)
