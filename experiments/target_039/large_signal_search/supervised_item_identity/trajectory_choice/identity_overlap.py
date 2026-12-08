"""Audit exact roster overlap and fixed intent-filter accuracy by prior item exposure."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import WORK

HERE = Path(__file__).resolve().parent
EARLY = ("early-same", "early-diff")
LATE = ("late-same", "late-diff", "late-same-near", "late-diff-near")
CUTOFF = 1789689600


def read(tag, key):
    return np.load(WORK / tag / f"{key}.npy", mmap_mode="r")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_keys(roster):
    a = roster[:, :2].astype(np.int64)
    assert np.all(a >= 0) and np.all(a[:, 0] != a[:, 1])
    return (a.min(axis=1) << 32) | a.max(axis=1)


def ordered_choices(tag, weights):
    # Rebuild the four-slot conditional margin from the original int8 embeddings
    # and frozen scalar axes. Casting before subtraction matches the stored model.
    v, users, ctx = (read(tag, k) for k in ("cvec", "user", "ctx"))
    cos = np.zeros(len(v), dtype="f8")
    for start in range(0, len(v), 4096):
        sl = slice(start, start + 4096)
        u, c = users[ctx[sl]].astype("f8"), v[sl].astype("f8")
        denominator = np.sqrt((u*u).sum(1)) * np.sqrt((c*c).sum(1))
        np.divide((u*c).sum(1), denominator, where=denominator > 0, out=cos[sl])
    def margin(a):
        return (a[::4] - a[1::4]) + (a[2::4] - a[3::4])
    raw = np.load(WORK / "intent-filter" / f"{tag}.npy", mmap_mode="r")
    axes = {"real": raw[:, 0], "shuffled": raw[:, 1], "bag": raw[:, 0, ::4]}
    base = margin(cos)
    return {"cosine": base, **{k: base * weights['cosine'] + margin(a.astype('f8')) @ weights[k] for k, a in axes.items()}}


def accuracy(margins, unique_index):
    n = len(margins)
    if n == 0:
        return {"accuracy": None, "unique_pair_balanced_accuracy": None, "correct": 0, "ties": 0}
    _, inv, counts = np.unique(unique_index, return_inverse=True, return_counts=True)
    correct, ties = (margins > 0), (margins == 0)
    hits = correct + 0.5*ties
    macro = (np.bincount(inv, weights=hits) / counts).mean()
    return {"accuracy": float(hits.mean()), "unique_pair_balanced_accuracy": float(macro), "correct": int(correct.sum()), "ties": int(ties.sum())}


def summary(mask, keys, predictions):
    count = int(mask.sum())
    scores = {k: accuracy(p[mask], keys[mask]) for k,p in predictions.items()}
    diffs = {}
    real = predictions['real'][mask]
    for name in ('cosine', 'shuffled', 'bag'):
        other = predictions[name][mask]
        diffs[name] = dict(fixed_strict=int(((real>0)&(other<0)).sum()), harmed_strict=int(((real<0)&(other>0)).sum()),
                           delta=scores['real']['accuracy'] - scores[name]['accuracy'] if count else None)
    return dict(comparisons=count, unique_pairs=int(len(np.unique(keys[mask]))), scores=scores, real_vs=diffs)


def intersection(left, right):
    return int(len(np.intersect1d(left, right)))


def near_membership(near, large):
    # Full row equality is stricter than unordered item equality and retains orientation of both buyers.
    row_set = {tuple(x) for x in large.tolist()}
    exact = np.array([tuple(x) in row_set for x in near.tolist()])
    common_buyers = np.isin(near[:,4:6], large[:,4:6]).sum(axis=1)
    return dict(identical_six_columns=int(exact.sum()), not_in_main=int((~exact).sum()),
                distinct_item_pairs_in_main=intersection(pair_keys(near), pair_keys(large)),
                rows_with_item_pair_in_main=int(np.isin(pair_keys(near), pair_keys(large)).sum()),
                rows_with_both_feeds_in_main=int(np.isin(near[:,2:4], large[:,2:4]).all(axis=1).sum()),
                rows_with_both_buyers_in_main=int((common_buyers==2).sum()),
                rows_with_one_buyer_in_main=int((common_buyers==1).sum()),
                rows_with_neither_buyer_in_main=int((common_buyers==0).sum()))


def main():
    roster = {tag: read(tag, 'roster') for tag in EARLY+LATE}
    for tag, rows in roster.items():
        order = (0, 1, 1, 0)
        assert np.array_equal(read(tag, 'item').reshape(-1,4), rows[:, order])
        assert np.array_equal(read(tag, 'feed').reshape(-1,4), rows[:,(2,2,3,3)])
        assert np.array_equal(read(tag, 'uid')[read(tag, 'ctx')].reshape(-1,4), rows[:,(4,4,5,5)])
    first = np.vstack([roster[t] for t in EARLY])
    ids, pairs, buyers = np.unique(first[:, :2]), np.unique(pair_keys(first)), np.unique(first[:, 4:6])
    early_all_buyers = np.load(WORK.parent / 'early-buyers.npy', mmap_mode='r')
    training = {t: dict(rows=len(roster[t]), unique_buyers=len(np.unique(roster[t][:,4:6])), unique_item_ids=len(np.unique(roster[t][:,:2])),
                       unique_item_pairs=len(np.unique(pair_keys(roster[t]))), latest=int(read(t,'time').max())) for t in EARLY}
    assert max(d['latest'] for d in training.values()) < CUTOFF
    training['union'] = dict(rows=len(first), unique_buyers=len(buyers), unique_item_pairs=len(pairs), unique_item_ids=len(ids))
    ref = json.loads((HERE/'intent_filter/source.json').read_text())['results']
    wt = WORK/'intent-filter/pair-weights.npz'
    output = {}
    with np.load(wt) as weights:
        for tag in LATE:
            r = roster[tag]
            idx = pair_keys(r)
            seen_pair = np.isin(idx, pairs)
            seen_id = np.isin(r[:,:2], ids)
            n_seen = seen_id.sum(1)
            p = ordered_choices(tag, weights)
            sections = {
                'all': np.ones(len(r), bool), 'known_pair': seen_pair, 'novel_pair': ~seen_pair,
                'novel_pair_both_ids_seen': (~seen_pair) & (n_seen==2),
                'one_id_seen': n_seen==1, 'neither_id_seen': n_seen==0,
            }
            assert np.all(n_seen[seen_pair]==2) and not np.any(np.isin(r[:,4:6], buyers))
            assert not np.any(np.isin(r[:,4:6], early_all_buyers)) and read(tag,'time').min()>=CUTOFF
            hold_ids, hold_pairs = np.unique(r[:,:2]), np.unique(idx)
            overlap = dict(unique_buyers=len(np.unique(r[:,4:])), buyer_ids_seen_in_fit=intersection(r[:,4:], buyers),
                           buyer_ids_seen_in_entire_early_train=intersection(r[:,4:],early_all_buyers),
                           unique_item_ids=len(hold_ids), unique_item_ids_seen=intersection(hold_ids, ids), unique_item_ids_novel=len(hold_ids)-intersection(hold_ids,ids),
                           a_id_seen_rows=int(seen_id[:,0].sum()), b_id_seen_rows=int(seen_id[:,1].sum()),
                           unique_item_pairs=len(hold_pairs), unique_item_pairs_seen=intersection(hold_pairs,pairs),
                           unique_item_pairs_seen_in_source_early_same=intersection(hold_pairs,pair_keys(roster['early-same'])),
                           unique_item_pairs_seen_in_source_early_diff=intersection(hold_pairs,pair_keys(roster['early-diff'])),
                           earliest_time=int(read(tag,'time').min()), latest_time=int(read(tag,'time').max()))
            groups = {name: summary(m,idx,p) for name,m in sections.items()}
            for method, result in groups['all']['scores'].items():
                for key in ('correct','ties','accuracy'):
                    assert np.isclose(result[key],ref[tag][method][key],rtol=0.,atol=1e-13),(tag,method,key)
            output[tag] = dict(overlap=overlap, groups=groups)
            if tag.endswith('-near'):
                output[tag]['membership_in_main_late'] = near_membership(r, roster[tag[:-5]])
    within_period = {}
    for period,tags in [('early',EARLY),('late',LATE[:2])]:
        left,right = (roster[t] for t in tags)
        within_period[period] = dict(buyers_shared_across_same_and_diff=intersection(left[:,4:6],right[:,4:6]),
                                     feeds_shared_across_same_and_diff=intersection(left[:,2:4],right[:,2:4]),
                                     pairs_shared_across_same_and_diff=intersection(pair_keys(left),pair_keys(right)))
    result = dict(definition='seen means present in either early 2x2 fit roster, pair unordered; query is assignment of two real buyers to opposite choices; exact ties count 0.5; accuracy also macro-averaged over distinct unordered item pairs',
                  cutoff=CUTOFF, training=training, source_weight_sha256=digest(wt), source_report_sha256=digest(HERE/'intent_filter/source.json'),
                  exact_reproduction_of_published_full_sample_scores=True, within_period_overlap=within_period, holdout=output)
    dst = HERE/'identity-overlap.json'
    tmp=dst.with_suffix('.partial.json'); tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n'); tmp.replace(dst)
    print(dst)
    for t,o in output.items():
        print(t,o['overlap'],o.get('membership_in_main_late',''))
        for name,g in o['groups'].items():
            print(name,g['comparisons'],g['unique_pairs'],[g['scores'][k]['accuracy'] for k in ('cosine','real','shuffled','bag')])


if __name__ == '__main__':
    main()
