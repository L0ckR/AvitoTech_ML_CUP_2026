"""Label-free Public action on the exact released native float32 logits."""
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from ...episode_return.train import Codebook
from ...exact_covisits.bridge.test_bound import exhaustive_check, per_feed
from ...exact_covisits.recent.release import OUT as RELEASE, apply, arrays
from ...exact_covisits.release.features import TEST
from ...exact_covisits.release.submit import choice, reconstruct_choice
from ..model import TOPICS, calendar
from . import match
from .bound import bounds_for_orders
from .roster import official_public_mask

HERE = Path(__file__).resolve().parent
KEYS = ['feed_id', 'item_id']


def frozen_weights():
    """Replay the production-only matching and compare with the stored coefficient arrays."""
    with np.load(match.WORK / 'source.npz') as data:
        events = match.events(data)
    roster = match.selected_roster()
    included = ~np.isin(events['feed'], roster['selected_feed_id'].to_numpy())
    included &= ~np.isin(events['feed'], roster['control_feed_id'].to_numpy())
    pairs = match.pair(events, included, 7156)
    calculated = match.fitted(events, pairs)
    path = match.OUT / 'public.npz'
    with np.load(path) as saved:
        weights = {k: saved[k] for k in ['real', 'shuffle']}
    errors = {}
    for name, values in weights.items():
        assert values.shape == (TOPICS,) and np.isfinite(values).all()
        errors[name] = float(abs(values - calculated[name]).max())
        np.testing.assert_allclose(values, calculated[name], atol=1e-8, rtol=0)
    left, right = pairs
    reported = json.loads((HERE / 'matches.json').read_text())['public']['fit']
    assert len(left) == reported['matched']
    assert np.count_nonzero(events['y'][left] != events['y'][right]) == reported['opposite_winners']
    return weights, dict(coefficient_sha256=choice.digest(path), source_match_pairs=len(left),
                         opposite_winners=reported['opposite_winners'], max_absolute_replay_error=errors)


def public_data():
    key, base, _, _, _ = reconstruct_choice()
    control_keys, old, recent = arrays('test')
    assert control_keys.cast(key.schema).equals(key)
    recipe = json.loads((RELEASE.parent / 'submission.json').read_text())
    assert choice.digest(RELEASE) == recipe['sha256']
    archived = pl.read_parquet(RELEASE).sort(KEYS)
    assert archived.select(KEYS).equals(key)
    estimated = apply(base, old, recent, key['feed_id'].to_numpy(), recipe['calibration'])
    original = archived['score'].to_numpy()
    assert original.dtype == np.float32 and np.isfinite(original).all()
    np.testing.assert_array_equal(original, estimated)
    del base, control_keys, old, recent, estimated
    with np.load('/tmp/avito-choice-expert/test.npz') as packed:
        feed, offset, ts = [packed[k] for k in ['feed', 'offset', 'timestamp']]
        public, boundary = official_public_mask(ts)
        ids = feed[public]
        roster = json.loads((HERE / 'roster.json').read_text())['test_pub']
        hash_ids = hashlib.sha256(np.sort(ids.astype('<i4')).tobytes()).hexdigest()
        assert len(ids) == 8580 and hash_ids == roster['sha256_sorted_feed_ids_int32_le']
        count = np.diff(offset)
        selected_rows = np.repeat(public, count)
        frame = pl.DataFrame({
            'feed_id': np.repeat(feed, count)[selected_rows], 'item_id': packed['item'][selected_rows],
            'category_id': packed['cat'][selected_rows], 'item_id__embedding_idx': packed['cand_idx'][selected_rows],
            'timestamp': np.repeat(ts, count)[selected_rows]}).sort(KEYS)
    raw = (pl.scan_parquet(str(TEST / '*.parquet')).select(*frame.columns)
           .filter(pl.col('timestamp') <= boundary['timestamp'])
           .explode(['item_id', 'category_id', 'item_id__embedding_idx']).sort(KEYS).collect())
    assert raw.cast(frame.schema).equals(frame)
    archived = archived.filter(pl.col('feed_id').is_in(ids))
    assert archived.select(KEYS).equals(frame.select(KEYS).cast(key.schema))
    book = Codebook(TEST.parent)
    node = book.nodes(frame['item_id__embedding_idx'], frame['category_id'])
    _, weekend, _ = calendar(frame['timestamp'].to_numpy())
    assert weekend.all()
    allowed = (node >= 0) & (weekend == 1)
    feeds = frame['feed_id'].to_numpy()
    starts = np.r_[0, np.flatnonzero(np.diff(feeds)) + 1]
    ends = np.r_[starts[1:], len(feeds)]
    assert len(starts) == 8580 and len(feeds) == roster['candidate_rows']
    receipt = dict(archive_sha256=recipe['sha256'], bit_exact_all_test_rows_reconstructed=len(original),
                   public_input_fields_replayed_from_raw=list(frame.columns), public_feeds=len(starts),
                   public_candidates=len(feeds), public_uncoded_candidates=int((~allowed).sum()),
                   public_cutoff=boundary, public_roster_sha256=hash_ids, topic_definition='category_id * 64 + first_code',
                   score_precision='native float32 values from the archived two-bank release',
                   max_candidates=int(max(ends-starts)))
    return archived['score'].to_numpy(), frame['item_id'].to_numpy(), node, allowed, starts, ends, receipt


def action(weight, base, items, node, allowed, starts, ends):
    increment = np.zeros(len(base), dtype=float)
    increment[allowed] = weight[node[allowed]]
    after = (base.astype(float) + increment).astype('f4')
    assert np.isfinite(after).all()
    exact = []; outer = []; metadata = []; composition = []; top_order = []; numerically_checked = 0
    for a, b in zip(starts, ends):
        ss = slice(a, b)
        old, new, ii = base[ss], after[ss], items[ss]
        best, loose, id_order, *info = per_feed(old, new, ii)
        before_id = ii[np.lexsort((ii, -old))]; after_id = ii[np.lexsort((ii, -new))]
        independent = bounds_for_orders(before_id, after_id)
        np.testing.assert_allclose(independent, id_order, rtol=0, atol=2e-15)
        if numerically_checked < 12 and 2 <= len(ii) <= 12 and (best[1] > 0 or info[0]):
            np.testing.assert_allclose(exhaustive_check(old,new), best, rtol=0, atol=3e-15)
            numerically_checked += 1
        exact.append(best); outer.append(loose); metadata.append(info)
        top_order.append(not np.array_equal(before_id[:10],after_id[:10]))
        composition.append(len(set(before_id[:10]) - set(after_id[:10])))
    exact = np.array(exact); outer = np.array(outer); metadata = np.array(metadata)
    composition = np.array(composition)
    return dict(delta_full_ndcg_exact=exact.mean(axis=0).tolist(), conservative_outer_bounds=outer.mean(axis=0).tolist(),
                feeds_changed_order=int((metadata[:,3]>0).sum()), candidates_changed_rank=int(metadata[:,3].sum()),
                feeds_changed_first=int(metadata[:,4].sum()), feeds_changed_any_rank_in_first_ten=sum(top_order),
                feeds_changed_first_ten_set=int((composition>0).sum()), total_entries_replaced_in_first_ten=int(composition.sum()),
                disputed_tie_feeds=int((metadata[:,0]>0).sum()), disputed_tie_items=int(metadata[:,0].sum()),
                tied_blocks_before=int(metadata[:,1].sum()), tied_blocks_after=int(metadata[:,2].sum()),
                candidates_nonzero_increment=int((increment!=0).sum()), exhaustive_short_actual_feeds=numerically_checked)


def main():
    weights, replay = frozen_weights()
    base, items, node, allowed, starts, ends, receipt = public_data()
    outcomes = {k:action(w, base, items, node, allowed, starts, ends) for k,w in weights.items()}
    result = dict(objective='Equal weight per complete feed. Attainable [minimum, maximum] over arbitrary nonempty binary labels; negatives first in tied scores. Changed-order diagnostics break ties by ascending item_id.',
                  frozen_action='Apply the respective stored production coefficient once to the native logit, on weekends only. Unknown topics get zero. Cast back to float32.',
                  weights=replay, baseline_and_test=receipt, public=outcomes)
    (HERE / 'public-action.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps(outcomes, indent=2),flush=True)


if __name__ == '__main__':
    main()
