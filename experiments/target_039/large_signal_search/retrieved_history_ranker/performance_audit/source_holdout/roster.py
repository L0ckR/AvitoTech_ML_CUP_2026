"""Build the earlier source-buyer holdout using features and times before reading click labels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np

from ... import domain


HERE = Path(__file__).resolve().parent
DATA = Path("/tmp/avito-sequential-transducer")
ARRAYS = Path("/tmp/avito-retrieved-history-ranker/source-holdout/roster.npz")
EXCLUDED_SHA = "64128b021c0f67da8ff6311ee60dd1b6501667bccd27f5eb214c8029b6cc9903"
SOURCE_FIT_SHA = "bbda73b96d1d0e9f426b1227950f4bba5de713dc17f3430baf1da10e99f7fb4d"
# Fixed before inspecting any click count or ranking result.
MIN_LENGTH = 50
PRIMARY_P = .5
SECONDARY_P = .8


def arr(folder, name):
    return np.load(folder / f"{name}.npy", allow_pickle=False, mmap_mode="r")


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values)).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dirs(split):
    return [DATA / split / f"{i:03d}" for i in range(512 if split == "train" else 64)]


def aggregate(folder, names):
    return np.concatenate([arr(p, names) for p in folder])


class DetectorRows(SimpleNamespace):
    def __len__(self):
        return len(self.size)


def probability(part, folder, local, positions, n):
    choices = list(domain.CACHE.glob(f"{part:03d}-*.npy"))
    if len(choices) != 1:
        raise ValueError(f"Expected exactly one archived detector result for shard {part}")
    path = choices[0]
    pp = np.load(path, mmap_mode="r", allow_pickle=False)
    if pp.shape != arr(folder, "size").shape or pp.dtype != np.float32:
        raise ValueError(f"Unexpected probability archive in shard {part}")
    subset = DetectorRows(part=part, size=n, offset=np.r_[0, n.cumsum()])
    for name in ("pos", "cat", "x", "rank2", "idx"):
        setattr(subset, name, arr(folder, name)[positions])
    cfg, _ = domain.calibration()
    z, gap, valid, _ = domain.statistics(subset, cfg["proxy"])
    reproduced = domain.posterior(z, domain.stratum(n, gap), cfg["mixture"])
    reproduced[~valid] = 0.
    values = pp[local]
    np.testing.assert_array_equal(values.view("u4"), reproduced.view("u4"))
    if not np.all(np.isfinite(values) & (values >= 0) & (values <= 1)) or np.any(valid & (n < MIN_LENGTH)):
        raise ValueError("Invalid detector values or validity mask")
    return values, valid, path


def flat_positions(starts, lengths):
    offsets = np.r_[0, lengths.cumsum()]
    return np.repeat(starts - offsets[:-1], lengths) + np.arange(offsets[-1])


def duplicate_candidate_keys(folder):
    size, iid = (arr(folder, k) for k in ("size", "iid"))
    pairs = np.repeat(np.arange(len(size), dtype="u8") << 32, size) | iid.astype("u4")
    pairs.sort()
    return pairs[:-1][pairs[:-1] == pairs[1:]]


def summarize(users, sizes, positives):
    count = len(sizes)
    known = users[users > 0]
    def counts(mask):
        return dict(feeds=int(mask.sum()), candidates=int(sizes[mask].sum()), positives=int(positives[mask].sum()))
    return dict(feeds=count, candidates=int(sizes.sum()), buyers=int(np.unique(known).size),
                repeat_known_buyer_feeds=int(len(known)-np.unique(known).size), anonymous_feeds=int((users == 0).sum()),
                positives=int(positives.sum()), feeds_with_positive=int((positives > 0).sum()),
                feeds_with_multiple_positives=int((positives > 1).sum()),
                lengths=dict(min=int(sizes.min()) if count else None, median=float(np.median(sizes)) if count else None,
                             mean=float(np.mean(sizes)) if count else None, max=int(sizes.max()) if count else None),
                length_composition={name:counts(mask) for name, mask in {
                    "under_50":sizes < 50, "exactly_50":sizes == 50, "51_119":(sizes > 50) & (sizes < 120),
                    "120_plus":sizes >= 120}.items()})


def build():
    train, val = dirs("train"), dirs("val")
    val_user, val_time, val_feed = (aggregate(val, k) for k in ("uid", "timestamp", "feed"))
    known = val_user > 0
    buyers = np.unique(val_user[known])
    if digest(buyers) != EXCLUDED_SHA:
        raise ValueError("Buyer exclusion differs from the native source training trajectory")
    first = np.full(len(buyers), np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(first, np.searchsorted(buyers, val_user[known]), val_time[known])

    # Globally disjoint feed IDs prove that candidate pairs cannot cross one split to another.
    all_feeds = aggregate(train, "feed")
    test_feed = aggregate(dirs("test"), "feed")
    universe = np.concatenate((all_feeds, val_feed, test_feed))
    if len(all_feeds) != 3_151_208 or len(val_feed) != 14_423 or len(test_feed) != 28_595:
        raise ValueError("Unexpected split sizes")
    if np.unique(universe).size != len(universe):
        raise ValueError("A feed ID appears multiple times within or across the official splits")
    del all_feeds, universe
    for folder in (*val, *dirs("test")):
        if len(duplicate_candidate_keys(folder)):
            raise ValueError(f"Repeated candidate key in official feed file {folder}")

    chunks = []
    fitted_hash = hashlib.sha256()
    key_hash = hashlib.sha256()
    cache_hash = hashlib.sha256()
    for part, folder in enumerate(train):
        user, feed, time, size = (arr(folder, k) for k in ("uid", "feed", "timestamp", "size"))
        idx = np.searchsorted(buyers, user).clip(0, len(buyers)-1)
        fitted = user != buyers[idx]
        fitted_hash.update(np.ascontiguousarray(feed[fitted], dtype="<i4"))
        fitted_hash.update(np.ascontiguousarray(size[fitted], dtype="<i4"))
        local = np.flatnonzero(~fitted)
        if not len(local):
            continue
        n = size[local]
        off = arr(folder, "offset")
        pos = flat_positions(off[local], n)
        pp, valid, prob_path = probability(part, folder, local, pos, n)
        cache_hash.update(bytes.fromhex(file_sha(prob_path)))
        pair = np.column_stack((np.repeat(feed[local], n), arr(folder, "iid")[pos])).astype("<i4", copy=False)
        cutoff = first[idx[local]]
        before = time[local] < cutoff
        key_hash.update(np.ascontiguousarray(pair[np.repeat(before, n)]))
        chunks.append(dict(part=np.full(len(local), part, np.int16), local=local.astype(np.int32),
                           row_start=off[local], feed_id=feed[local], user_id=user[local], timestamp=time[local],
                           first_val_timestamp=cutoff, size=n, p_random=pp, reliable=valid, before=before))
    if fitted_hash.hexdigest() != SOURCE_FIT_SHA:
        raise ValueError("Complement of held buyers differs from the actual source-training roster")
    full = {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    before = full["before"]
    records = {k:v[before] for k,v in full.items() if k != "before"}
    records["primary"] = records["reliable"] & (records["size"] >= MIN_LENGTH) & (records["p_random"] >= PRIMARY_P)
    high = records["reliable"] & (records["size"] >= MIN_LENGTH) & (records["p_random"] >= SECONDARY_P)
    frozen = digest(records["feed_id"][records["primary"]].astype("<i4", copy=False))

    # The roster, primary and secondary subsets are now fixed. Read native labels once, for description.
    all_n, all_u, all_pos, selected_pos = [], [], [], []
    duplicate_fit_candidates = 0
    duplicate_fit_feeds = []
    for part, folder in enumerate(train):
        size, off, iid = (arr(folder, k) for k in ("size", "offset", "iid"))
        if off[0] != 0 or off[-1] != len(iid) or not np.array_equal(np.diff(off), size) or np.any(size <= 0):
            raise ValueError(f"Incorrect native group boundaries in shard {part}")
        # Within-shard group plus uint32 item is injective. Global feed uniqueness already checked above.
        repeated = duplicate_candidate_keys(folder)
        if len(repeated):
            dup = np.unique(repeated >> 32).astype(np.intp)
            held = full["local"][full["part"] == part]
            if np.intersect1d(dup, held).size:
                raise ValueError(f"Repeated held feed-item key in shard {part}")
            duplicate_fit_candidates += len(repeated)
            duplicate_fit_feeds.extend(arr(folder, "feed")[dup].tolist())
        label = arr(folder, "target")
        if len(label) != len(iid) or label.min() < 0 or label.max() > 1:
            raise ValueError(f"Invalid source click label in shard {part}")
        positives = np.add.reduceat(label, off[:-1], dtype=np.int32)
        all_n.append(np.asarray(size)); all_u.append(np.asarray(arr(folder, "uid"))); all_pos.append(positives)
        selected_pos.append(positives[full["local"][full["part"] == part]])
    pos = np.concatenate(selected_pos)
    records["positives"] = pos[before]
    stages = {"all_train":summarize(np.concatenate(all_u), np.concatenate(all_n), np.concatenate(all_pos)),
              "train_of_excluded_buyers":summarize(full["user_id"], full["size"], pos)}
    for name, mask in {"strictly_before_first_official_val":np.ones(len(high), bool),
                       "length_at_least_50":records["size"] >= MIN_LENGTH,
                       "detector_valid":records["reliable"], "primary_p_at_least_0_5":records["primary"],
                       "high_p_at_least_0_8":high}.items():
        stages[name] = summarize(records["user_id"][mask], records["size"][mask], records["positives"][mask])
        stages[name]["fraction_of_all_prior_feeds"] = float(mask.mean())
        stages[name]["fraction_of_official_known_buyers"] = stages[name]["buyers"] / len(buyers)
    chosen = stages["strictly_before_first_official_val"]["feeds"]
    info = dict(stages=stages, official_known_buyers=len(buyers), official_val_feeds=len(val_feed),
                official_val_known_feeds=int(known.sum()), strictly_later_or_simultaneous=int((~before).sum()),
                excluded_buyer_ids_sha256=EXCLUDED_SHA, source_fit_native_feed_sizes_sha256=SOURCE_FIT_SHA,
                primary_source_feed_order_sha256=frozen,
                before_source_native_pair_order_sha256=key_hash.hexdigest(),
                detector_calibration_sha256=domain.calibration()[1], detector_archive_sha256=cache_hash.hexdigest(),
                detector_replayed_feeds=len(full["size"]), detector_bit_mismatches=0, primary_probability=PRIMARY_P,
                sensitivity_probability=SECONDARY_P, minimum_reliable_length=MIN_LENGTH,
                detector_reliability="M>=50, valid nonnegative and unique positions, nonconstant proxy ranks",
                policy="Frozen before reading labels. p_random is the archived model posterior, not an observed assignment.",
                rng="No random sampling; all qualifying rows in native (part,local) order.",
                global_keys=dict(source_feeds=len(np.concatenate(all_n)), source_candidates=stages["all_train"]["candidates"],
                                 duplicate_fit_candidate_rows=duplicate_fit_candidates,
                                 fit_feeds_with_duplicate_candidates=duplicate_fit_feeds,
                                 duplicate_held_feed_item_pairs=0, duplicate_official_val_and_test_pairs=0,
                                 duplicate_global_feed_ids=0,
                                 held_past_feeds=chosen, held_fit_buyer_overlap=0, held_vs_official_candidate_overlap=0),
                arrays={k:dict(dtype=str(v.dtype), sha256=digest(v)) for k,v in records.items()})
    ARRAYS.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=ARRAYS.parent, suffix=".npz", delete=False) as temp:
        np.savez_compressed(temp, **records)
        tmp = Path(temp.name)
    os.replace(tmp, ARRAYS)
    info["roster_npz_sha256"] = file_sha(ARRAYS)
    info["roster_path"] = str(ARRAYS)
    with NamedTemporaryFile(dir=HERE, mode="w", delete=False) as temp:
        json.dump(info, temp, indent=2, allow_nan=False)
        temp.write("\n")
        tmp = Path(temp.name)
    os.replace(tmp, HERE / "roster.json")
    return info


def load():
    """Feed-level arrays in native (part, local) order. Each row contains one strict train-before-val observation."""
    receipt = json.loads((HERE / "roster.json").read_text())
    if file_sha(ARRAYS) != receipt["roster_npz_sha256"]:
        raise ValueError("Different frozen source holdout")
    with np.load(ARRAYS, allow_pickle=False) as src:
        return dict(src)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    if parser.parse_args().rebuild:
        proof = build()
        print({k:s["feeds"] for k,s in proof["stages"].items()})
    else:
        rows = load()
        print(dict(feeds=len(rows["feed_id"]), primary=int(rows["primary"].sum())))
