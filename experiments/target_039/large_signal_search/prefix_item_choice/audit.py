"""Independent CPU audit of the fixed files; does not import acquisition or training scripts."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-prefix-item-choice")
SUP = Path("/tmp/avito-supervised-tower-choices")
VAL = Path("/tmp/avito-model-plan/real_val")
TRAIN = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
FILES = list(json.loads(Path("/tmp/avito-prospective-choices/inventory.json").read_text()).values())
VF = sorted((VAL / "impressions").glob("*.parquet"))
RNG = np.random.default_rng(624081)
FIELDS = ["item_id", "item_id__embedding_idx", "category_id", "event_type", "event_source"]
H = ["history__" + x for x in FIELDS]


def load(name, root=WORK):
    return np.load(root / (name + ".npy"), mmap_mode="r")


def subset_df(p, f, select):
    return pl.scan_parquet(p).filter(pl.col("feed_id").is_in(pl.Series(f).implode())).select(select).collect()


def split_meta(feeds):
    cols = ["feed_id", "user_id", "timestamp"]
    raw = pl.scan_parquet(FILES).select(cols).collect().sort("feed_id")
    val = pl.scan_parquet(VF).select(cols).collect().sort("feed_id")
    split, unique, report = {}, {}, {}
    mask = load("organic-fit")
    for part, ff in feeds.items():
        b = val if part == "val" else raw
        rows = np.searchsorted(b["feed_id"].to_numpy(), ff)
        info = b[rows]
        assert np.array_equal(ff, info["feed_id"])
        t = load("organic-timestamp") if part == "organic" else load("timestamp", SUP / part)
        assert np.array_equal(t, info["timestamp"])
        if part != "organic":
            assert np.array_equal(load("uid", SUP / part), info["user_id"])
        split[part] = info
        sels = [("fit", mask), ("hold", ~mask)] if part == "organic" else [(part, slice(None))]
        for name, s in sels:
            u = info["user_id"].to_numpy()[s]
            t = info["timestamp"].to_numpy()[s]
            unique[name] = np.unique(u[u > 0])
            report[name] = dict(rows=len(u), unknown_buyers=int((u <= 0).sum()),
                                known_buyers=len(unique[name]), min_timestamp=int(t.min()),
                                max_timestamp=int(t.max()))
    report["buyer_intersection_of_positive_ids"] = {
        f"{a}-{b}": int(np.intersect1d(unique[a], unique[b]).size) for a, b in combinations(unique, 2)}
    assert all(v == 0 for v in report["buyer_intersection_of_positive_ids"].values())
    assert all(report[a]["max_timestamp"] < report[b]["min_timestamp"]
               for a, b in zip(("fit", "hold", "source"), ("hold", "source", "val")))
    return split, report


def independent_donors(name, mask, rng):
    hist, cat, src = (load("organic-" + k) for k in ("history", "cat", "source"))
    item, code = (load("train-" + k) for k in ("items", "codes"))
    owners, slots = [], []
    available = (hist != 0).sum(1)
    candidates = np.flatnonzero(mask & (available >= 6))
    # Draw the same recorded seed stream. Reconstruct memberships from packed item identity.
    u = rng.random((len(candidates), 16))
    limits = np.minimum(16, available[candidates] - 4)
    u[np.arange(16)[None, :] >= limits[:, None]] = 2
    picked = np.argsort(u, axis=1)[:, :4]
    for a in range(0, len(candidates), 8192):
        own = np.repeat(candidates[a:a + 8192], 4)
        pos = picked[a:a + 8192].ravel()
        t = hist[own, pos]
        raw_ids = item[t]
        legal = ((pos < np.repeat(limits[a:a + 8192], 4)) & (raw_ids > 0)
                 & (code[t] > 0) & (cat[own, pos] > 0))
        blocked = ((item[hist[own]] == raw_ids[:, None]) & (np.arange(32) > pos[:, None])).any(1)
        owners.append(own[legal & ~blocked])
        slots.append(pos[legal & ~blocked])
    own, pos = np.concatenate(owners), np.concatenate(slots)
    token = hist[own, pos]
    c, s, sid = cat[own, pos].astype("i4"), src[own, pos].astype("i4"), code[token].astype("i4") - 1
    # Different key composition, same strata ordering, preserving RNG draws.
    donors, rivals = [], []
    for dimensions in ((c, sid, s), (c, sid // 64, s), ()):
        random_order = rng.random(len(own))
        order = np.lexsort((random_order, *reversed(dimensions)))
        if dimensions:
            aligned = np.stack([d[order] for d in dimensions], axis=1)
            begins = np.r_[0, np.flatnonzero(np.any(aligned[1:] != aligned[:-1], axis=1)) + 1]
        else:
            begins = np.array([0])
        lens = np.diff(np.r_[begins, len(own)])
        delta = rng.integers(1, np.maximum(2, lens))
        ix = np.arange(len(own)) - np.repeat(begins, lens)
        partner = np.empty(len(own), dtype=np.int32)
        partner[order] = order[np.repeat(begins, lens) + (ix + np.repeat(delta, lens)) % np.repeat(lens, lens)]
        competitor = token[partner].copy()
        competitor[own[partner] == own] = 0
        for a in range(0, len(own), 32768):
            w = slice(a, a + 32768)
            rid = item[competitor[w]]
            invalid = ((rid <= 0) | (rid == item[token[w]]) |
                       ((item[hist[own[w]]] == rid[:, None]) & (np.arange(32) > pos[w, None])).any(1))
            competitor[w][invalid] = 0
        donors.append(partner)
        rivals.append(competitor)
    before = np.flatnonzero(np.any(np.column_stack(rivals), axis=1))
    rng.shuffle(before)
    stored = load(name + "-tasks")
    assert np.array_equal(stored, np.column_stack([own, pos, token, *rivals])[before])
    chosen = RNG.choice(len(stored), 192, replace=False)
    base = before[chosen]
    witness = [(int(o), int(p), int(t), []) for o, p, t in zip(own[base], pos[base], token[base])]
    for k in range(3):
        selected = rivals[k][base]
        for j in np.flatnonzero(selected):
            d = donors[k][base[j]]
            witness[j][-1].append((k, int(own[d]), int(pos[d]), int(selected[j])))
    return witness, dict(reconstructed_all_rows=len(before), sample=len(witness),
                         available_rivals=(stored[:, 3:] != 0).sum(0).tolist())


def raw_events(df):
    # Collapse adjacent IDs only after dropping actions without a usable lookup index.
    events = []
    for raw in zip(*(df[h] for h in H), strict=True):
        if raw[0] <= 0 or raw[1] < 0:
            continue
        if not events or events[-1][0] != raw[0]:
            events.append(raw)
    return events


def vec_bank(part):
    root = TRAIN / "item_embeddings" if part == "train" else VAL
    meta = json.loads((root / "data.meta").read_text())
    return np.memmap(root / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def assert_rows(part, fs, wanted, frame):
    bank = "val" if part == "val" else "train"
    vec, codes = load(bank + "-vectors"), load(bank + "-codes")
    raw_vec = vec_bank(bank)
    raw_sid = np.load(f"/tmp/avito-revisit-duels/rq-{bank}.npy", mmap_mode="r")
    token = load(part + "-history")
    packed = [load(part + "-" + name) for name in ("idx", "cat", "type", "source")]
    full = {}
    counts = Counter()
    for i in wanted:
        row = frame[int(fs[i])]
        events = raw_events(row)
        short = events[:32]
        n = len(short)
        for k, a in enumerate(packed):
            assert list(a[i, :n]) == [e[k + 1] for e in short] and np.all(a[i, n:] == -1)
        t = token[i, :n]
        raw = np.array([e[1] for e in short], dtype="i4")
        assert (t > 0).all() and (token[i, n:] == 0).all()
        assert np.array_equal(vec[t], raw_vec[raw])
        assert np.array_equal(codes[t], raw_sid[raw].astype("i4") + 1)
        if bank == "train":
            assert np.array_equal(load("train-items")[t], [e[0] for e in short])
        counts.update(raw_feeds=1, raw_hist_events=len(row[H[0]]), retained_events=n,
                      empty_sequences=int(not n), sequences_longer_than_32=int(len(events) > 32))
        full[int(i)] = events
    return full, dict(counts)


def chronology(train_files):
    # Known buyers with two strictly ordered impressions from a fixed random subset of shards.
    cols = ["user_id", "timestamp", "feed_id"]
    df = pl.scan_parquet(train_files).select(cols).filter(pl.col("user_id") > 0).collect()
    pairs = (df.sort("user_id", "timestamp", "feed_id").group_by("user_id")
             .agg(pl.col("timestamp").first().alias("t0"), pl.col("timestamp").last().alias("t1"),
                  pl.col("feed_id").first().alias("before"), pl.col("feed_id").last().alias("after"))
             .filter(pl.col("t1") > pl.col("t0")).sort("user_id"))
    sample = pairs[RNG.choice(len(pairs), min(len(pairs), 1200), replace=False)]
    keys = np.r_[sample["before"].to_numpy(), sample["after"].to_numpy()]
    rows = subset_df(train_files, keys, ["feed_id", H[0], H[3], H[4]])
    events = {row[0]: list(zip(*row[1:], strict=True)) for row in rows.iter_rows()}
    out = Counter()
    for before, after in zip(sample["before"], sample["after"]):
        a, b = events[before], events[after]
        out["raw_pairs"] += 1
        if len(a) < 8 or len(b) < 9:
            continue
        aset = set(a)
        # Eight stable events retained verbatim, with an event exclusive to the later snapshot
        # immediately adjacent on the newly observed side. Count both orientations identically.
        newer_first = any(b[q:q+8] == a[:8] and b[q-1][0] > 0 and b[q-1] not in aset
                          for q in range(1, len(b)-7))
        older_first = any(b[q:q+8] == a[-8:] and b[q+8][0] > 0 and b[q+8] not in aset
                          for q in range(len(b)-8))
        out["newest_first_only"] += int(newer_first and not older_first)
        out["oldest_first_only"] += int(older_first and not newer_first)
        out["both_signatures"] += int(older_first and newer_first)
    return dict(out)


def check_actual_encoder(collection):
    import sys

    import torch

    sys.path.insert(0, str(HERE.parents[3]))
    from experiments.target_039.large_signal_search.prefix_item_choice.model import Sequence

    torch.set_num_threads(2)
    torch.manual_seed(18702)
    net = Sequence().eval()
    owners = np.array([r[0] for r in collection])
    cut = torch.tensor([r[1] for r in collection])
    original = np.array(load("organic-history")[owners])
    unique = np.union1d(0, original)
    keys = torch.from_numpy(np.searchsorted(unique, original))
    bank = (torch.from_numpy(load("train-vectors")[unique]), torch.from_numpy(load("train-codes")[unique]))
    frame = {key: torch.from_numpy(load("organic-" + key)[owners]) for key in ("cat", "type", "source")}
    frame.update(history=keys, random=torch.rand(keys.shape))
    lo = torch.arange(32)[None, :] > cut[:, None]
    visible = lo & (torch.arange(32)[None, :] <= cut[:, None] + 24)

    def with_mask(keep):
        return {key: val.masked_fill(~keep, 0 if key in ("history", "random") else -1)
                for key, val in frame.items()}

    ix = torch.arange(len(owners))
    out = {"examples": len(ix)}
    with torch.inference_mode():
        for name, shuffled in (("ordered", False), ("shuffled", True)):
            a = net.state(ix, cut, frame, bank, shuffled)
            b = net.state(ix, cut, with_mask(visible), bank, shuffled)
            c = net.state(ix, cut, with_mask(~visible), bank, shuffled)
            out[name] = dict(max_change_after_masking_future_target_and_outside_window=float((a-b).abs().max()),
                             rows_changed_if_visible_prefix_removed=int(((a-c).abs().amax(1) > 1e-6).sum()))
            assert torch.equal(a, b) and out[name]["rows_changed_if_visible_prefix_removed"] == len(ix)
    return out


def main():
    ordered = lambda a: np.array(sorted(set(a)), dtype="i4")
    feeds = {"organic": load("organic-feed"), **{k: load("feed", SUP/k) for k in ("source", "val")}}
    meta, splits = split_meta(feeds)
    report = {"splits_from_raw_parquet": splits}
    report["eight_event_direction_from_repeat_buyers"] = chronology(list(np.asarray(FILES)[RNG.choice(len(FILES), 16, replace=False)]))
    print("Rosters, chronology", report, flush=True)
    rng = np.random.default_rng(45128)
    fit = load("organic-fit")
    pairs, summaries = {}, {}
    for name, mask in (("train", fit), ("hold", ~fit)):
        pairs[name], summaries[name] = independent_donors(name, mask, rng)
        print(name, summaries[name], flush=True)
    report["donor_replay"] = summaries
    wanted = {"organic": ordered([o for v in pairs.values() for o, _, _, _ in v] +
                                 [d for v in pairs.values() for *_, ds in v for _, d, _, _ in ds]),
              **{k: RNG.choice(len(feeds[k]), 128, replace=False) for k in ("source", "val")}}
    raw, stats = {}, {}
    for fold, parts, files in (("train", ("organic", "source"), FILES), ("val", ("val",), VF)):
        ids = np.concatenate([feeds[k][wanted[k]] for k in parts])
        table = subset_df(files, ids, ["feed_id", *H])
        rows = {r["feed_id"]: r for r in table.iter_rows(named=True)}
        assert len(rows) == len(ids)
        for part in parts:
            raw[part], stats[part] = assert_rows(part, feeds[part], wanted[part], rows)
    report["sampled_chains_vs_raw"] = stats
    sid = np.load("/tmp/avito-revisit-duels/rq-train.npy", mmap_mode="r")
    ids = load("train-items")
    buyer = meta["organic"]["user_id"].to_numpy()
    ts = meta["organic"]["timestamp"].to_numpy()
    for split, collection in pairs.items():
        c = Counter()
        for owner, slot, truth, ds in collection:
            all_events = raw["organic"][owner]
            tar = all_events[slot]
            assert tar[0] == ids[truth]
            past = {h[0] for h in all_events[slot+1:32]}
            later = {h[0] for h in all_events[:slot]}
            outside = {h[0] for h in all_events[32:]}
            assert tar[0] not in past
            c["truth_events"] += 1
            c["truncated_prefix_target_seen_beyond_32"] += int(tar[0] in outside)
            c["target_repeats_in_newer_hidden_events"] += int(tar[0] in later)
            c["visible_preceding_events"] += len(all_events[slot+1:min(slot+25, 32)])
            for k, other, pos, competitor in ds:
                ev = raw["organic"][other][pos]
                assert int(ids[competitor]) == ev[0] != tar[0]
                assert ev[0] not in past and buyer[owner] != buyer[other]
                if k <= 1:
                    assert ev[2] == tar[2] and ev[4] == tar[4]
                    divisor = 1 if k == 0 else 64
                    assert sid[ev[1]] // divisor == sid[tar[1]] // divisor
                c[f"verified_rival_{k}"] += 1
                c[f"donor_snapshot_later_{k}"] += int(ts[other] > ts[owner])
        report.setdefault("raw_task_checks", {})[split] = dict(c)
    report["actual_cpu_encoder_mask_test_untrained_weights"] = check_actual_encoder(pairs["train"] + pairs["hold"])
    report["limits"] = [
        "Individual action timestamps are absent. Direction is corroborated by later snapshots of the same known buyer.",
        "Time separation is exact for feed timestamps. Histories may reach back across a snapshot cutoff.",
        "The network reads at most 24 older actions among the latest 32 adjacent-distinct, indexable listings. Older actions outside the stored 32 may include the same ID.",
        "Hard distractors are real observations from different buyers in the same split. They are synthetic choices and can come from a later donor snapshot within the split.",
        "The independent codebook comparison checks lookup against the existing original RQ assignment, not that the initial codebook fit was correct.",
        "The raw source check covers sampled historical inputs. It does not attest candidate scoring or optimizer behavior.",
    ]
    (HERE/"audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
