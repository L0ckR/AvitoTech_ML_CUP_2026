"""Early-only choices of source checkpoints and weights on two pre-existing ranking models."""
import argparse
import json
from functools import partial
from types import SimpleNamespace
import numpy as np
import polars as pl
from avito_ranker.metrics import ndcg_per_feed
from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import zscore
from ..fdx_pilot import blend, verify
from .data import OUT
from .model import ARMS, STEPS

WEIGHTS = (0., .03, .075, .15, .30, .50, .75, 1.)
NATIVE = HOST / 'dec04_native'
RICH = NATIVE / 'panel-density160/covis'
SOURCE_PAIRS = {
    'joint': [('joint','control'), ('joint_with_readout','control')],
    'delayed': [('delayed','click'), ('shuffled','click'), ('delayed','shuffled')],
    'gradient': [('align','uniform'), ('align','density'), ('density','uniform')],
    'cohorts': [('density','uniform'), ('density_last','uniform_last')],
    'student': [('student','teacher_mean')],
    'student_preview': [('student','teacher_mean')],
    'student_averaged': [('student','teacher_mean')],
    'student_teachers': [('calibrated','standardized'),('calibrated','single_density')],
    'first_large': [('rich','previous'), ('rich','warm'), ('rich_swa','previous'), ('rich_swa','rich')],
    'examination': [('multiplicative','additive'), ('terminal_mixture','additive')],
    'snapshots': [('selected','swa'), ('selected','early')],
    'event_weights': [('observed','all'), ('observed','feed_open'), ('observed','shuffled')],
    'refresh': [('fresh','replay'),('fresh','parent'),('replay','parent')],
    'cohort_average': [('parameter','logits'),('logits','density_swa'),('parameter','density_swa')],
}
BLEND_PAIRS = {'affinity': ('cross_buyer', 'same_offer'), 'density': ('uniform','density-covis'),
               'gradient': ('density','align'), 'delayed': ('shuffled','delayed'),
               'joint': ('control','joint_with_readout'), 'cohorts': ('uniform','density'),
               'student': ('teacher_mean','student'), 'student_preview': ('teacher_mean','student'),
               'student_averaged': ('teacher_mean','student'),
               'student_teachers': ('standardized','calibrated'),
               'first_large': ('previous','rich'),
               'examination': ('additive','terminal_mixture'), 'snapshots': ('swa','selected'),
               'event_weights': ('shuffled','observed'),'refresh':('replay','fresh'),
               'cohort_average': ('logits','parameter')}


def teacher_members(split):
    from ..dec04_native.distill import rich_checkpoint
    members = [(NATIVE/'exam-adapted','early'), (RICH/'exam-uniform',rich_checkpoint(RICH/'exam-uniform')),
               (RICH/'exam-adapted',rich_checkpoint(RICH/'exam-adapted')),
               (C/'dec04_neural/e125-checkpoints','source'),(C/'dec04_neural/e125-density/density-covis','source'),
               (NATIVE/'warm-covis','covis')]
    return [np.load(p / f'{name}-{split}.npy',mmap_mode='r') for p,name in members]


def teacher_scores(split, sizes, *, control=False):
    from ..dec05_soft_targets.aggregate import iter_logits
    pieces = teacher_members(split)
    rule=json.loads((NATIVE/'distilled/teachers.json').read_text())['aggregation']
    if rule['members']!=['exam','uniform','density','e125','e125_covis','native_covis']:
        raise ValueError('Teacher roster differs from student training')
    if control:
        rule = {'form':'z_logits', 'temperature':1.}
    out=np.empty(int(sizes.sum()),'f4')
    for rows, block in iter_logits(pieces,sizes,rule,weights=np.array([1.,1.,1.,.75,.75,1.])[:,None]):
        out[rows]=block
    return zscore(out,sizes)


def inputs(split, n, trial):
    if trial == 'student_teachers':
        return {'calibrated':{0:teacher_scores(split,n)},'standardized':{0:teacher_scores(split,n,control=True)},
                'single_density':{0:zscore(np.load(RICH/'exam-adapted'/f'swa-{split}.npy'),n)}}
    if trial == 'cohort_average':
        return {name:{0:zscore(np.load(path),n)} for name,path in (
            ('parameter',HOST/'dec05_cohort_average'/f'parameter-{split}.npy'),
            ('logits',HOST/'dec05_cohort_average'/f'logits-{split}.npy'),
            ('density_swa',RICH/'exam-adapted'/f'swa-{split}.npy'))}
    if trial=='refresh':
        path=RICH/'exam-adapted'
        tag=json.loads((path/'teacher-choice.json').read_text())['checkpoint']
        data={arm:{0:zscore(np.load(HOST/'dec05_refresh'/f'{arm}-{split}.npy'),n)} for arm in ('fresh','replay')}
        data['parent']={0:zscore(np.load(path/f'{tag}-{split}.npy'),n)}
        return data
    if trial == 'event_weights':
        from ..dec05_event_weights.affinity import ARMS
        x=np.load(HOST/'dec05_event_weights'/f'{split}.npy',mmap_mode='r')
        return {arm:{0:zscore(x[:,i],n)} for i,arm in enumerate(ARMS)}
    if trial == 'snapshots':
        return {arm:{0:zscore(np.load(folder/f'{arm}-{split}.npy'),n)}
                for arm,folder in [('swa',RICH/'exam-adapted'),('early',RICH/'exam-adapted'),
                                   ('selected',HOST/'dec05_checkpoints')]}
    if trial == 'first_large':
        return {name:{0:zscore(np.load(path / f'{tag}-{split}.npy'),n)}
                for name,path,tag in [('previous',NATIVE/'exam-adapted','early'),
                                      ('warm',NATIVE/'warm-covis','covis'),
                                      ('rich',RICH/'exam-adapted','early'),('rich_swa',RICH/'exam-adapted','swa')]}
    if trial == 'examination':
        return {arm:{0:zscore(np.load(HOST/'dec05_examination'/f'{arm}-{split}.npy'),n)}
                for arm in ('additive','multiplicative','terminal_mixture')}
    if trial == 'cohorts':
        return {name+suffix:{0:zscore(np.load(RICH / arm / f'{tag}-{split}.npy'), n)}
                for name,arm in [('density','exam-adapted'),('uniform','exam-uniform')]
                for suffix,tag in [('', 'early'),('_last','source'),('_swa','swa')]}
    if trial in ('student','student_preview','student_averaged'):
        student = NATIVE / 'distilled' / {'student':'exam-student','student_preview':'two-epochs',
                                          'student_averaged':'average-early'}[trial]
        return {'teacher_mean':{0:teacher_scores(split,n)},'student':{0:zscore(np.load(student/f'early-{split}.npy'),n)}}
    if trial == 'gradient':
        d = HOST / 'dec05_gradient/e125'
        return {arm: {0: zscore(np.load(d / f'{tag}-{split}.npy'), n)}
                for arm, tag in [('uniform','uniform'), ('density','density'),
                                 ('align','align-full' if split=='test' else 'align')]}
    if trial == 'delayed':
        return {arm: {0: zscore(np.load(HOST / 'dec05_delayed' / f'{arm}-{split}.npy'), n)}
                for arm in ('click', 'delayed', 'shuffled')}
    if trial == 'joint':
        d = HOST / 'dec05_joint'
        sample = zscore(np.load(d / f'joint-{split}.npy'), n)
        affinity = zscore(np.load(d / f'affinity-{split}.npy'), n)
        control = np.load(HOST / 'dec04_native/warm-covis' / f'covis-{split}.npy')
        return {'control': {0: zscore(control, n)}, 'joint': {0: sample},
                'joint_with_readout': {w: (1-w)*sample+w*affinity for w in (0., .05, .15, .30)}}
    if trial == 'density':
        folder = C / 'dec04_neural/e125-density'
        return {
            arm: {0: zscore(np.load(folder / arm / f'source-{split}.npy'), n)}
            for arm in ('uniform', 'density', 'density-covis')
        }
    x = np.load(OUT / f'{split}-features.npy', mmap_mode='r')
    return {
        arm: {step: zscore(x[:, ai * len(STEPS) + si], n) for si, step in enumerate(STEPS)}
        for ai, arm in enumerate(ARMS)
    }


def anchor(name, mode, n, *, files=None):
    if files is not None and name in files:
        return zscore(np.load(files[name][mode]), n)
    if name == 'strict_cohort':
        p=RICH/'comparison'/f'strict_gradient-{mode}.npy'
    elif name == 'strict_rich':
        p=RICH/'first-comparison'/f'strict_gradient-{mode}.npy'
    elif name in ('strict_gradient','historical_gradient'):
        tag = 'strict_competitors' if name == 'strict_gradient' else 'historical'
        p = HOST/'dec05_gradient/e125'/f'{tag}-{mode}.npy'
    elif name == 'strict':
        p = HOST / 'dec04_streams' / f'control-covis-source-{mode}.npy'
    elif name == 'strict_competitors':
        suffix = 'test' if mode=='test' else f'{mode}-val'
        p = HOST / 'dec05_competitors/ep2' / f'control-{suffix}.npy'
    else:
        p = HOST / 'dec04_ensemble/historical' / ('test.npy' if mode == 'test' else f'{mode}-val.npy')
    return zscore(np.load(p), n)


def run(trial, *, output=None, anchor_files=None):
    folder = {'joint': HOST / 'dec05_joint', 'affinity': OUT, 'density': OUT / trial,
              'delayed': HOST / 'dec05_delayed', 'gradient': HOST / 'dec05_gradient/e125',
              'cohorts': RICH/'comparison', 'student': NATIVE/'distilled/comparison',
              'first_large': RICH/'first-comparison', 'examination': HOST/'dec05_examination',
              'snapshots': HOST/'dec05_checkpoints', 'event_weights':HOST/'dec05_event_weights',
              'refresh':HOST/'dec05_refresh','cohort_average':HOST/'dec05_cohort_average',
              'student_preview':NATIVE/'distilled/two-epochs','student_averaged':NATIVE/'distilled/average-early',
              'student_teachers':NATIVE/'distilled/teacher-comparison'}[trial]
    if output is not None:
        folder = output
    read_anchor = partial(anchor, files=anchor_files)
    folder.mkdir(exist_ok=True, parents=True)
    table, off, n, g = layout('val')
    u, f, t = [table[k].to_numpy() for k in ('user_id', 'feed_id', 'timestamp')]
    early = (t > validation.FIT_END) & (t <= validation.TUNE_END)
    late = t > validation.TUNE_END
    er = early[g]
    y = np.load(blend.FLAT / 'val/cand_target.npy')
    keys = np.column_stack((f[g], np.load(blend.FLAT / 'val/cand_item_id.npy')))
    valid = verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), table, g, keys)
    np.testing.assert_array_equal(valid['target'].to_numpy(), y)
    scorer, signature = validation.organizer_scorer(C / 'baseline.zip')
    vf = inputs('val', n, trial)
    report = dict(organizer=signature, selected_on_early_feeds=int(early.sum()), solo={}, blends={})
    te, _, nt, tg = layout('test')
    test_keys = np.column_stack((te['feed_id'].to_numpy()[tg], np.load(blend.FLAT / 'test/cand_item_id.npy')))
    tf = inputs('test', nt, trial)
    ne = n[early]
    oe = ne.cumsum() - ne

    def tune(v):
        return float(ndcg_per_feed(v, y[er], oe, ne).mean())

    def checked(v, selection):
        per = ndcg_per_feed(v, y, off, n)[selection]
        cut = valid.select('feed_id', 'target').with_columns(pl.Series('score', v)).filter(selection[g])
        result = float(scorer(cut)['ndcg'])
        np.testing.assert_allclose(result, per.mean(), atol=1e-10, rtol=0)
        return per, result

    selected = {}
    all_feeds = np.ones(len(n), bool)
    for arm, checkpoints in vf.items():
        step = max(checkpoints, key=lambda i: tune(checkpoints[i][er]))
        v = checkpoints[step]
        selected[arm] = step
        report['solo'][arm] = dict(step=step, early=tune(v[er]), all=checked(v, all_feeds)[1], late=checked(v, late)[1])

    anchors = ('strict_competitors', 'historical') if trial in SOURCE_PAIRS else ('strict', 'historical')
    if trial in ('first_large','examination','cohorts','student','snapshots'):
        anchors = ('strict_gradient', 'historical_gradient')
    if trial in ('event_weights','refresh'):anchors=('strict_rich','historical_gradient')
    if trial in ('cohort_average','student_preview','student_teachers','student_averaged'):anchors=('strict_cohort','historical_gradient')
    for arm, reference in SOURCE_PAIRS.get(trial, ()):
        score = vf[arm][selected[arm]]
        ref = vf[reference][0]
        pairs = report['solo'][arm]['paired_'+reference] = {}
        for key, mask in [('all', all_feeds), ('late', late)]:
            pairs[key] = blend.pair(
                ndcg_per_feed(score, y, off, n)[mask], ndcg_per_feed(ref, y, off, n)[mask],
                u[mask], f[mask])
    for name in anchors:
        forward = read_anchor(name, 'temporal', n)
        a = forward[er]
        choices = {}
        for arm, step in selected.items():
            b = vf[arm][step][er]
            grid = {w: tune((1-w)*a + w*b) for w in WEIGHTS}
            w = max(grid, key=grid.get)
            choices[arm] = dict(weight=w, early=grid[w])
        best = max(choices, key=lambda k: choices[k]['early'])
        section = dict(arms=choices, selected=best)
        for stage, mask in [('oof', all_feeds), ('temporal', late)]:
            control = forward if stage == 'temporal' else read_anchor(name, stage, n)
            base, section['baseline_'+stage] = checked(control, mask)
            vals = {}
            for arm, arm_report in choices.items():
                w = arm_report['weight']
                z = (1-w)*control + w*vf[arm][selected[arm]]
                if arm == best:
                    np.save(folder / f'{name}-{stage}.npy', z)
                vals[arm], arm_report[stage] = checked(z, mask)
                arm_report[stage+'_vs_anchor'] = blend.pair(vals[arm], base, u[mask], f[mask])
            ref, experiment = BLEND_PAIRS[trial]
            section['paired_'+stage] = blend.pair(vals[experiment], vals[ref], u[mask], f[mask])
        w = choices[best]['weight']
        z = (1-w)*read_anchor(name, 'test', nt) + w*tf[best][selected[best]]
        np.save(folder / f'{name}-test.npy', z)
        section['submission'] = blend.serialize_submission(folder / f'{name}-submission.parquet', z, test_keys, blend.TEMPLATE)
        report['blends'][name] = section
        print(name, best, choices[best], flush=True)
    temp = folder / 'results.tmp'
    temp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temp.replace(folder / 'results.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial', nargs='?', choices=BLEND_PAIRS, default='affinity')
    run(parser.parse_args().trial)
