"""Build the verified two-seed pure graph correction on the unchanged published test ensemble."""
from pathlib import Path
import json
import tempfile

import numpy as np
import polars as pl
import torch

from evaluate import write_submission
from .run import predict
from .model import GraphRanker
from .data import ANCHOR,HERE,WORK,R02,KEY,feature_table,digest,write
from .evaluate import map_to_archive
from ..exact_covisits.recent.release import HERE as COV
from ..exact_covisits.release.submit import reconstruct_choice,choice
from ...observation_model.neural_cache import load_data
from ..r02_tuning.run import FEATURES

TEST=Path('/tmp/avito-ml-cup-2026/neural-raw/test')

def main(tag='',mode='pure'):
    result=json.loads((HERE/(tag+'results.json')).read_text())
    assert mode in ('pure','replace')
    for v in result.values():
        assert v['variants'][f'both_{mode}_real']['delta']>0
        for control in ('zero','shuffled'):
            assert v['paired'][f'{mode}_real_to_{control}']['delta']>0
    keys,choice_logit,starts,sizes,_=reconstruct_choice()
    incumbent_path=COV/'submission-choice-covisits-two-periods.parquet'
    ref=json.loads((COV/'submission.json').read_text());assert choice.digest(incumbent_path)==ref['sha256']
    orig=pl.read_parquet(incumbent_path).sort(KEY)
    assert orig.select(KEY).equals(keys) and len(orig)==2_904_806
    f,i,b=[orig[k].to_numpy() for k in [*KEY,'score']]
    p=torch.load(ANCHOR,map_location='cpu',weights_only=True)
    data=load_data(TEST,FEATURES.parent/'test',p)
    ordered=data.keys.with_row_index('native').sort(KEY)
    assert ordered.select(KEY).cast(keys.schema).equals(keys)
    z=dict(raw=orig,data=data,src=ordered['native'].to_numpy(),feed=f,it=i)
    groups,_,info=feature_table(z,'test',choice_logit);z['group']=groups
    scores=b.astype(float).copy()
    audits={}
    for seed in [42,666]:
        state=torch.load(ANCHOR.parent.parent/f'seed-{seed}/pretrained.pt',map_location='cpu',weights_only=True)
        archive=pl.read_parquet(R02/f'seed-{seed}/submission.parquet').sort(KEY)
        assert archive.select(KEY).cast(keys.schema).equals(keys)
        logit=archive['score'].to_numpy()
        a={}
        for arm in (['real','zero'] if mode=='pure' else ['real']):
            path=WORK/f'{tag if arm!="zero" else ""}seed-{seed}-{arm}.pt';weights=torch.load(path,map_location='cpu',weights_only=True)
            model=GraphRanker(state);model.load_state_dict(weights,strict=True);model.cuda().eval()
            v=predict(z,model,np.arange(len(data)),arm,'cuda')
            assert np.isfinite(v).all()
            a[arm]=map_to_archive(v,logit,f,i)
            audits[f'{seed}_{arm}']=digest(path.read_bytes())
        reference=a['zero'] if mode=='pure' else logit
        scores+=(a['real'].astype(float)-reference)/3
    output=HERE/f'submission-{tag}graph-context-{mode}-r02-42-666.parquet'
    scores=scores.astype('f4')
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        path=Path(tmp)/output.name
        write_submission(keys.with_columns(pl.Series('score',scores)),choice.TEMPLATE,path)
        back=pl.read_parquet(path);template=pl.read_parquet(choice.TEMPLATE)
        assert back.schema==template.schema and back.select(KEY).equals(template.select(KEY)) and len(sizes)==28595
        np.testing.assert_array_equal(back.sort(KEY)['score'].to_numpy(),scores)
        path.replace(output)
    note=dict(file=output.name,integration=mode,sha256=choice.digest(output),checkpoint_sha256=audits,input=info,rows=len(f),feeds=len(sizes),
              public_parent_sha256=ref['sha256'],template_sha256=choice.digest(choice.TEMPLATE))
    write(HERE/(tag+mode+'-submission.json'),note);print(note,flush=True)
