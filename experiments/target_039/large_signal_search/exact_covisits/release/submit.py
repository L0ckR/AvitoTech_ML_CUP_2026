"""Rebuild native two-seed choice logits and add the frozen exact-history witness."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from ...choice_expert.release import submit as choice

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / 'results.json'
WITNESS = Path('/tmp/avito-exact-test/witness.parquet')
OUTPUT = HERE / 'submission-choice-exact-witness.parquet'
KEYS = choice.KEYS


def verified_frame(path, checksum, keys, values):
    assert choice.digest(path) == checksum, path
    frame = pl.read_parquet(path, columns=[*KEYS, *values]).sort(KEYS)
    assert frame.select(KEYS).cast(keys.schema).equals(keys)
    assert frame.select(pl.all_horizontal([pl.col(k).is_finite().fill_null(False) for k in values]).all()).item()
    return frame


def reconstruct_choice():
    audit = json.loads((choice.HERE / 'submission.json').read_text())
    predecessor = json.loads((choice.GATE / 'public-result.json').read_text())
    assert choice.digest(choice.TEMPLATE) == audit['template_sha256']
    template = pl.read_parquet(choice.TEMPLATE)
    assert template.schema == choice.SCHEMA
    keys = template.select(KEYS).sort(KEYS)
    feed, items = (keys[k].to_numpy() for k in KEYS)
    starts, sizes = choice.components(feed)
    assert (len(keys), len(starts)) == (2904806, 28595)
    assert keys.select(pl.struct(KEYS).n_unique()).item() == len(keys)
    prev = verified_frame(choice.ROOT / predecessor['local_artifact'], audit['incumbent_sha256'], keys, ['score'])
    assert predecessor['local_sha256'] == audit['incumbent_sha256']
    ranks = prev['score'].to_numpy()
    np.testing.assert_array_equal(choice.ordinal(feed, items, ranks), ranks)
    raw = [verified_frame(choice.R02 / f'seed-{seed}' / 'submission.parquet',
                          audit['original_r02_test_sha256'][str(seed)], keys, ['score'])['score'].to_numpy().astype(float)
           for seed in (42, 666, 2026)]
    native = np.mean(raw, axis=0)
    del raw
    raw_sorted = native[np.lexsort((native, feed))] + 1e-10 * (np.arange(len(feed)) - np.repeat(starts, sizes))
    anchor = np.empty_like(native)
    anchor[np.lexsort((ranks, feed))] = raw_sorted
    np.testing.assert_array_equal(choice.ordinal(feed, items, anchor), ranks)
    expert = [verified_frame(choice.TESTS[seed], audit['inputs'][str(seed)], keys, ['direct', 'intrinsic'])
              for seed in (42, 666)]
    def average(field):
        a, b = (frame[field].to_numpy().astype(float) for frame in expert)
        return 0.5 * (a + b)
    personal = average('direct') - average('intrinsic')
    controls = json.loads((choice.HERE / 'equal-42-666.json').read_text())
    w = controls['weights']['personal_vs_intrinsic']
    assert w == audit['weights'] and controls['fit_feeds'] == audit['calibration_feeds'] == 7533
    score = (w['base'] * choice.centered(anchor, starts, sizes) +
             w['expert'] * (choice.centered(personal, starts, sizes) / w['scale'])).astype(np.float32)
    saved = verified_frame(choice.OUT, audit['sha256'], keys, ['score'])['score'].to_numpy()
    np.testing.assert_array_equal(saved, score)
    return keys, score, starts, sizes, audit


def release(witness_path, output):
    keys, base, starts, sizes, old = reconstruct_choice()
    witness = pl.read_parquet(witness_path, columns=[*KEYS, 'any_witness']).sort(KEYS)
    assert witness.select(KEYS).cast(keys.schema).equals(keys)
    assert witness.schema['any_witness'] == pl.Boolean and not witness['any_witness'].null_count()
    signal = witness['any_witness'].to_numpy()
    assert signal.any() and not signal.all()
    validation = json.loads(RESULTS.read_text())
    coeff = validation['coefficients']['any_witness']
    assert validation['fit_feeds'] == 7533
    assert all(validation['official'][s]['variants']['any_witness']['delta'] > 0 for s in ('early','late'))
    assert all(np.isfinite(i) and i>0 for i in coeff.values())
    # Reproduce calibration() in the same arithmetic order, including its float32 final scores.
    cov = choice.centered(signal.astype(float), starts, sizes) / coeff['scale']
    score64 = coeff['base'] * base.astype(float) + coeff['expert'] * cov
    scores = score64.astype(np.float32)
    feeds, items = (keys[k].to_numpy() for k in KEYS)
    base_rank = choice.ordinal(feeds, items, base)
    final_rank = choice.ordinal(feeds, items, scores)
    effective_step = coeff['expert'] / (coeff['scale'] * coeff['base'])
    # Independently replay from saved float32 base and counts per slate. Also inspect the
    # only admissible changes in the underlying real-valued order, without using labels.
    reorder_from_rounding = 0
    before_ties = 0
    after_ties = 0
    max_err = 0.
    changed_feeds = 0
    for left, n in zip(starts, sizes):
        s = slice(left, left+n)
        yes = signal[s]
        orig = base[s].astype(float)
        delta = (yes.astype(float) - int(yes.sum())/int(n)) * coeff['expert'] / coeff['scale']
        check = (coeff['base'] * orig + delta).astype('f4')
        max_err = max(max_err, float(np.max(np.abs(check-scores[s]))))
        np.testing.assert_array_equal(check, scores[s])
        expected = np.lexsort((items[s], -check))
        expected_rank = np.empty(n, 'i4'); expected_rank[expected] = np.arange(n, 0, -1)
        np.testing.assert_array_equal(expected_rank, final_rank[s])
        ideal = np.lexsort((items[s], -(orig + effective_step * yes)))
        roundoff = int(np.sum(ideal != expected))
        if roundoff:
            # Each disagreement must be an exact tie created by the public float32 schema.
            np.testing.assert_array_equal(scores[s][ideal], scores[s][expected])
        reorder_from_rounding += roundoff
        before_ties += n - len(np.unique(base[s]))
        after_ties += n - len(np.unique(scores[s]))
        changed_feeds += np.any(base_rank[s] != final_rank[s])
    changed = base_rank != final_rank
    size_per_row = np.repeat(sizes, sizes)
    supported_counts = np.add.reduceat(signal.astype(np.int32), starts)
    stats = {
        'test_rows':len(keys),'test_feeds':len(starts),'supported_candidates':int(signal.sum()),
        'supported_feeds':int((supported_counts>0).sum()),'mixed_support_feeds':int(((supported_counts>0)&(supported_counts<sizes)).sum()),
        'changed_feeds':int(changed_feeds), 'changed_candidates':int(changed.sum()),
        'changed_first':int((changed & (final_rank == size_per_row)).sum()),
        'changed_top10_memberships':int(((final_rank > size_per_row-10) & (base_rank <=size_per_row-10)).sum()),
        'entered_top10_witnessed':int((signal & (final_rank > size_per_row-10) & (base_rank <=size_per_row-10)).sum()),
        'base_tied_candidate_surplus':int(before_ties),'output_tied_candidate_surplus':int(after_ties),
        'rank_differences_from_unrounded_due_to_float32_ties':reorder_from_rounding,
        'new_top1_witnessed':int((signal & changed & (final_rank==size_per_row)).sum()),
        'unexpected_witness_down':int((signal & (final_rank<base_rank)).sum()),
        'unexpected_nonwitness_up':int((~signal & (final_rank>base_rank)).sum())}
    assert stats['unexpected_witness_down'] + stats['unexpected_nonwitness_up'] <= reorder_from_rounding
    assert scores.shape == (old['rows'],) and np.isfinite(scores).all()
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        path = Path(td)/output.name
        write_submission(keys.with_columns(pl.Series('score',scores)),choice.TEMPLATE,path)
        saved=pl.read_parquet(path)
        assert saved.schema==choice.SCHEMA and saved.select(KEYS).equals(pl.read_parquet(choice.TEMPLATE,columns=KEYS))
        np.testing.assert_array_equal(saved.sort(KEYS)['score'].to_numpy(),scores)
        if output.exists():
            assert choice.digest(output)==choice.digest(path), 'Existing output differs'
        else:
            path.replace(output)
    note = {
        **stats, 'output':str(output), 'bytes':output.stat().st_size, 'sha256':choice.digest(output),
        'input_sha256':{'template':old['template_sha256'],'incumbent_before_choice':old['incumbent_sha256'],
                        'r02':old['original_r02_test_sha256'],'choice_experts':old['inputs'],'choice_release':old['sha256'],
                        'witness':choice.digest(witness_path),'exact_covisits_results':choice.digest(RESULTS)},
        'calibration_feeds':validation['fit_feeds'],'witness_calibration':coeff,'effective_bonus_in_choice_logit_units':effective_step,
        'native_choice_reconstruction':'All float32 scores exactly equal the archived two-seed choice release.',
        'witness_reconstruction_max_score_difference':max_err,'template_schema_order_keys_unique':'passed',
        'validation':{w:validation['official'][w]['variants']['any_witness'] for w in ('early','late')},
        'schema':{k:str(v) for k,v in choice.SCHEMA.items()}}
    dest = output.parent/'submission.json'
    tmp=dest.with_name(f'.submission-{os.getpid()}.json')
    tmp.write_text(json.dumps(note,indent=2,allow_nan=False)+'\n');tmp.replace(dest)
    print(json.dumps(note,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--witness',type=Path,default=WITNESS)
    ap.add_argument('--output',type=Path,default=OUTPUT)
    args=ap.parse_args()
    release(args.witness,args.output)
