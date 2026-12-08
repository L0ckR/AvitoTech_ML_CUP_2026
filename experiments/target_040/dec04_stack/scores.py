"""Combine frozen train-only scores, using earlier official val feeds for model selection."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy.special import ndtri

from .. import validation
from ..fdx_pilot import blend, verify

C = blend.CACHE
OUT = C / 'dec04_stack'
ALIGN = json.loads(blend.ALIGNMENT.read_text())
# All sources are trained on train and evaluated without fitting to official val.
# The two additional geometric features below are produced by a train-only encoder.
SOURCES = {
    'fdx': 'fdx-pilot-all/fdx-{s}.npy',
    'teacher1': 'fdx-pilot-all/baseline-{s}.npy',
    'teacher2': 'fdx-pilot-all/teacher-{s}.npy',
    'small': 'fdx-20pct/fdx-{s}.npy',
    'small1': 'fdx-20pct/baseline-{s}.npy',
    'small2': 'fdx-20pct/teacher-{s}.npy',
    'graph': 'graph192-601/mean-544-{s}.parquet',
    'light': 'light192-907/mean-512-{s}.parquet',
    'gru': 'gru128-1531/mean-512-{s}.parquet',
    'r02': 'graph-pool/r02-{s}.parquet',
    'student64': 'student512-1621/mean-64-{s}.parquet',
}
SMALL = ['small','small1','small2']
FULL = ['fdx','teacher1','teacher2']
OTHER = ['graph','light','gru','r02','student64']
PARENTS = FULL + SMALL + OTHER
MODES = ['z', 'probit', 'rank', 'exp']


def data(split):
    table, rowfeed, keys = blend.load_split(blend.FLAT, split, ALIGN[split])
    keyframe = pl.DataFrame(keys, schema=validation.KEYS, orient='row')
    raw = {}
    for model, spec in SOURCES.items():
        path = C / spec.format(s=split)
        if path.suffix == '.npy':
            arr = np.load(path, allow_pickle=False)
        else:
            df = pl.read_parquet(path, columns=[*validation.KEYS, 'score'])
            if len(df) != len(keys):
                raise ValueError(f'Incomplete {path}')
            arr = keyframe.join(df, on=validation.KEYS, how='left', validate='1:1', maintain_order='left')['score'].to_numpy()
        if arr.shape != (len(keys),) or not np.isfinite(arr).all():
            raise ValueError(f'Invalid row scores in {path}')
        raw[model] = arr.astype('f',copy=False)
    return table, rowfeed, keys, raw


def variants(table, rowfeed, raw):
    sizes = table['M'].to_numpy().astype('i8')
    starts = table['cand_off'].to_numpy().astype('i8')
    mats = {mode: np.empty((len(rowfeed),len(raw)),dtype='f') for mode in MODES}
    for idx, s in enumerate(raw.values()):
        mean = (np.add.reduceat(s.astype('d'), starts) / sizes).astype('f')
        u = s - mean[rowfeed]
        sd = np.sqrt(np.add.reduceat(u.astype('d')**2, starts) / sizes).astype('f')
        z = np.clip(u / np.maximum(sd[rowfeed], 1e-6), -7, 7)
        rank = blend.midrank(s, rowfeed)
        prob = np.clip((rank - 0.5) / sizes[rowfeed], 1e-5, 1-1e-5)
        mats['rank'][:,idx] = prob
        mats['probit'][:,idx] = ndtri(prob)
        mats['z'][:,idx] = z
        ex = np.exp(z)
        mass = (np.add.reduceat(ex, starts) / sizes).astype('f')
        mats['exp'][:,idx] = ex/mass[rowfeed]
    return mats


def weights(**kwargs):
    vals = np.array([kwargs.get(k,0) for k in PARENTS],dtype='f')
    return vals/vals.sum()


def recipes():
    result = {}
    for m in PARENTS:
        result[m] = weights(**{m:1})
    base = weights(fdx=2,teacher1=1,teacher2=1)
    small = weights(small=2,small1=1,small2=1)
    diverse = weights(graph=2,light=1,gru=1,r02=1,student64=1)
    result['full trio'] = base
    result['20% trio'] = small
    result['other networks'] = diverse
    for ds in [0,.15,.3,.5]:
        big = (1-ds)*base + ds*small
        for mix in [0,.15,.3,.5]:
            result[f'small={ds}, other={mix}'] = (1-mix)*big + mix*diverse
    return result


def pack(scores, target, table, mask):
    from avito_ranker.metrics import ndcg_per_feed
    sizes=table['M'].to_numpy().astype('i8')
    keep=np.repeat(mask,sizes)
    sizes=sizes[mask]
    return ndcg_per_feed(scores[keep],target[keep],np.cumsum(sizes)-sizes,sizes)


def official_report(yframe, score, table, rowfeed, masks):
    scorer, signature=validation.organizer_scorer(C/'baseline.zip')
    df=yframe.with_columns(pl.Series('score',score))
    return {k:float(scorer(df.filter(mask[rowfeed]))['ndcg']) for k,mask in masks.items()}, signature


def save(name, split, score, keys):
    if not np.isfinite(score).all():
        raise ValueError('Nonfinite output')
    np.save(OUT/f'{name}-{split}.npy',score.astype('f'),allow_pickle=False)
    if split=='test':
        return blend.serialize_submission(OUT/f'{name}-submission.parquet',score.astype('f'),keys,blend.TEMPLATE)


def main():
    table, rowfeed, keys, models=data('val')
    target=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),table,rowfeed,keys)
    y=target['target'].to_numpy()
    masks=blend.wave_masks(table)
    matrices=variants(table,rowfeed,models)
    all_recipes=recipes()
    earlyrow=masks['early'][rowfeed]
    earlytable=table.filter(masks['early'])
    ones=np.ones(len(earlytable),dtype=bool)
    grid={}
    for mode,mat in matrices.items():
        em=mat[earlyrow]
        for name,w in all_recipes.items():
            score=em@w
            grid[(mode,name)]=float(pack(score,y[earlyrow],earlytable,ones).mean())
    result={}
    for task,restricted in [('frozen',False),('small',True)]:
        options = [k for k in grid if not restricted or k[1] in [*SMALL,'20% trio']]
        best=max(options,key=grid.get)
        score=matrices[best[0]]@all_recipes[best[1]]
        save(task,'val',score,keys)
        waves,scorer=official_report(target,score,table,rowfeed,masks)
        result[task]={'link':best[0],'recipe':best[1],'weights':dict(zip(PARENTS,all_recipes[best[1]].tolist())), 'waves':waves,'scorer':scorer}
    result['single']={}
    for model,s in models.items():
        values = pack(s,y,table,masks['all'])
        result['single'][model]={wave:float(values[m].mean()) for wave,m in masks.items()}
    result['early_grid']={str(key):value for key,value in grid.items()}
    del table,rowfeed,keys,models,matrices
    table,rowfeed,keys,raw=data('test')
    mats=variants(table,rowfeed,raw)
    for task in ('frozen','small'):
        chosen=result[task]
        score=mats[chosen['link']]@all_recipes[chosen['recipe']]
        chosen['test']=save(task,'test',score,keys)
    (OUT/'metrics.json').write_text(json.dumps(result, indent=2)+'\n')
    print({k:result[k] for k in ('frozen','small')},flush=True)


if __name__=='__main__':
    main()
