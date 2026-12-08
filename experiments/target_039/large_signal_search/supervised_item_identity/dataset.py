"""Pair a chosen listing with the nearest skipped listing in its actual category and feed."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl

from ..sequential_transducer.data import ROOT as SLATES, Shard

HERE = Path(__file__).resolve().parent
CACHE = Path("/tmp/avito-supervised-item-identity")
WIDTH = 10
OFFSETS = np.array([x for gap in range(1, WIDTH + 1) for x in (-gap, gap)], "i4")


def tie_side(feed, item):
    """A stable, pre-specified hash of keys, independent of which side is positive."""
    h = (feed.astype("u8") << np.uint64(32)) | item.astype("u8")
    h = (h ^ (h >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return ((h ^ (h >> np.uint64(31))) & np.uint64(1)).astype(bool)


def pair(shard, banned, used_feeds):
    target = shard.target
    chosen = np.flatnonzero(target == 1)
    who = np.searchsorted(shard.offset[1:], chosen, side="right")
    uids = shard.uid[who]
    keep = (uids > 0) & (shard.iid[chosen] > 0) & ~np.isin(uids, banned)
    info = Counter(raw_positives=len(chosen), known_nonvaltest_positives=int(keep.sum()),
                   raw_feeds=len(shard), raw_candidates=len(target))
    chosen, who = chosen[keep], who[keep]
    links = np.unique((shard.iid[chosen].astype("i8") << 32) | shard.uid[who].astype("i8"))
    last = np.maximum.reduceat(shard.pos, shard.offset[:-1])
    edge = np.where(last < 30, last - 2, last)
    p = shard.pos[chosen].astype("i4")
    regular = (p > 0) & (p < last[who]) & (p != edge[who])
    chosen, who, p = chosen[regular], who[regular], p[regular]
    info["regular_positive"] = len(chosen)

    # Production positions have gaps. Use actual position numbers instead of occurrence order.
    length = int(last.max()) + 1
    row = np.full((len(shard), length), -1, "i4")
    feed_of_row = np.repeat(np.arange(len(shard), dtype="i4"), shard.size)
    row[feed_of_row, shard.pos] = np.arange(len(shard.iid), dtype="i4")
    collisions = row[feed_of_row, shard.pos] != np.arange(len(shard.iid))
    duplicate_feeds = np.unique(feed_of_row[collisions])
    info["duplicate_position_feeds"] = len(duplicate_feeds)
    slots = p[:, None] + OFFSETS
    alternatives = row[who[:, None], slots.clip(0, length - 1)]
    valid = (alternatives >= 0) & (slots > 0) & (slots < last[who, None]) & (slots != edge[who, None])
    valid &= (shard.target[alternatives] == 0) & (shard.cat[alternatives] == shard.cat[chosen, None])
    valid &= (shard.iid[alternatives] > 0) & (shard.iid[alternatives] != shard.iid[chosen, None])
    for k in np.flatnonzero(np.isin(who, duplicate_feeds)):
        a,b = shard.offset[who[k]:who[k]+2]
        rows = np.arange(a,b)
        allowed = ((shard.target[rows] == 0) & (shard.cat[rows] == shard.cat[chosen[k]])
                   & (shard.iid[rows] > 0) & (shard.iid[rows] != shard.iid[chosen[k]])
                   & (shard.pos[rows] > 0) & (shard.pos[rows] < last[who[k]])
                   & (shard.pos[rows] != edge[who[k]]))
        rows = rows[allowed]
        for j, position in enumerate(slots[k]):
            matches = rows[shard.pos[rows] == position]
            valid[k,j] = bool(len(matches))
            if len(matches):
                alternatives[k,j] = matches[shard.iid[matches].argmin()]
    has_pair = valid.any(axis=1)
    valid, alternatives = valid[has_pair], alternatives[has_pair]
    who, chosen, p = who[has_pair], chosen[has_pair], p[has_pair]
    left = np.arange(len(chosen))
    first = valid.argmax(1)
    tied = (first % 2 == 0) & valid[left, first | 1]
    take_right = tie_side(shard.feed[who], shard.iid[chosen])
    first = np.where(tied & take_right, first | 1, first)
    negative = alternatives[left, first]
    active, ctx = np.unique(who, return_inverse=True)
    pairs = dict(pos=shard.iid[chosen], neg=shard.iid[negative], ctx=ctx.astype("i4") + used_feeds,
                 cat=shard.cat[chosen], ipos=shard.pos[chosen], ineg=shard.pos[negative],
                 pidx=shard.idx[chosen], nidx=shard.idx[negative],
                 xdiff=(shard.x[chosen].astype("f4")-shard.x[negative]).astype("f2"))
    for key, attr in [("feed", "feed"), ("uid", "uid"), ("user", "user"), ("time", "timestamp"), ("size", "size")]:
        pairs[key] = getattr(shard, attr)[active]
    info.update(pairs=len(chosen), feeds_with_pairs=len(active), negative_later=int((shard.pos[negative] > p).sum()),
                equidistant_ties=int(tied.sum()), tie_negative_later=int((take_right & tied).sum()))
    assert np.all((abs(p-shard.pos[negative]) <= WIDTH) & (shard.target[chosen] == 1))
    return pairs, links, info, who


def inspect_raw(source, pairs, source_rows, number, shift):
    rng = np.random.default_rng(123508 + number)
    take = rng.choice(len(source_rows), 7, replace=False)
    fields = ["feed_id", "user_id", "timestamp", "user_embedding", "item_id", "category_id", "target", "pos"]
    fields += ["item_id__embedding_idx", *[f"f{j}" for j in range(1,6)]]
    raw = pl.read_parquet(source, columns=fields)[source_rows[take]]
    records = []
    for k, obs in zip(take, raw.iter_rows(named=True), strict=True):
        c = int(pairs["ctx"][k])-shift
        assert (obs["feed_id"], obs["user_id"], obs["timestamp"]) == tuple(
            int(pairs[field][c]) for field in ("feed", "uid", "time"))
        assert np.array_equal(obs["user_embedding"], pairs["user"][c])
        p = int(pairs["ipos"][k]); q = int(pairs["ineg"][k])
        positive = int(pairs["pos"][k]); negative = int(pairs["neg"][k])
        category = int(pairs["cat"][k])
        last = max(obs["pos"])
        edge = last - 2 if last < 30 else last
        data = list(zip(obs["pos"], obs["item_id"], obs["category_id"], obs["target"], strict=True))
        assert (p, positive, category, 1) in data
        poss = [(a,b) for a,b,cat,y in data if y==0 and cat==category and b>0 and b!=positive
                and 0<a<last and a!=edge and 0<abs(a-p)<=WIDTH]
        assert (q, negative) in poss and 0<p<last and p!=edge
        gap = min(abs(p-a) for a,_ in poss)
        tied = sorted((a,b) for a,b in poss if abs(p-a)==gap)
        side = tie_side(np.array([obs['feed_id']]), np.array([positive]))[0]
        slot = max(a for a,_ in tied) if side else min(a for a,_ in tied)
        assert (q,negative) == (slot, min(b for a,b in tied if a==slot))
        jp = data.index((p,positive,category,1)); jn = data.index((q,negative,category,0))
        assert (obs["item_id__embedding_idx"][jp],obs["item_id__embedding_idx"][jn]) == (pairs["pidx"][k],pairs["nidx"][k])
        xp=np.array([obs[f"f{j}"][jp] for j in range(1,6)],dtype="f4")
        xn=np.array([obs[f"f{j}"][jn] for j in range(1,6)],dtype="f4")
        np.testing.assert_array_equal((xp-xn).astype("f2"),pairs["xdiff"][k])
        assert len(data)==pairs["size"][c]
        records.append([number,obs['feed_id'],positive,negative,p,q])
    return records


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    banned = np.unique(np.concatenate([np.load(p, mmap_mode="r") for split in ("val","test")
                            for p in sorted((SLATES/split).glob("[0-9][0-9][0-9]/uid.npy"))]))
    banned = banned[banned>0]
    assert len(banned)==40956
    inventory = {int(Path(s).name.split("-")[1]):Path(s) for s in json.loads(
        Path("/tmp/avito-prospective-choices/inventory.json").read_text()).values()}
    arrays = defaultdict(list); links=[]; replay=[]
    info = Counter(); gaps=np.zeros(WIDTH+1,"i8")
    for number in range(512):
        shard = Shard("train",number)
        shift = info["feeds_with_pairs"]
        pairs, unique_links, local, source_rows = pair(shard,banned,shift)
        if number%16==0:
            replay.extend(inspect_raw(inventory[number],pairs,source_rows,number,shift))
        info.update(local)
        gaps+=np.bincount(np.abs(pairs["ipos"]-pairs["ineg"]),minlength=WIDTH+1)
        links.append(unique_links)
        for k,v in pairs.items():
            arrays[k].append(v)
        if (number+1)%64==0:
            print(number+1, info["pairs"], flush=True)

    assert info["raw_positives"]==5446872 and info["known_nonvaltest_positives"]==5179557
    assert info["raw_feeds"]==3151208 and info["raw_candidates"]==246745836
    all_links=np.unique(np.concatenate(links))
    assert len(all_links)==5179462
    keys,degree=np.unique((all_links>>32).astype("i4"),return_counts=True)
    assert len(keys)==3499491 and (degree>=2).sum()==762809
    report=dict(shards=512, banned_known_users=len(banned), **info,
                abs_position_gap=gaps.tolist(), source_positive_buyer_item_pairs=len(all_links),
                checked_against_raw_pairs=len(replay),checked_against_raw_shards=len(set(r[0] for r in replay)),
                sample_replay_sha256=hashlib.sha256(np.asarray(replay,dtype="<i8").tobytes()).hexdigest(),
                sample_raw_replay=replay[:12], files={})
    with tempfile.TemporaryDirectory(dir=CACHE) as temp:
        tmp=Path(temp)
        def save(name,a):
            f=tmp/(name+".npy")
            np.save(f,a,allow_pickle=False)
            with f.open("rb") as inp: digest=hashlib.file_digest(inp, "sha256").hexdigest()
            report["files"][name] = dict(shape=list(a.shape),dtype=str(a.dtype),sha256=digest)
        for name, blocks in arrays.items():
            a=np.concatenate(blocks)
            if name=="uid":
                assert np.all(a>0) and not np.isin(a,banned).any()
                report["pair_buyers"]=len(np.unique(a))
            if name=="feed": assert len(np.unique(a))==len(a)
            if name=="time": report["source_timestamp_range"]=[int(a.min()),int(a.max())]
            save(name,a)
        save("all_positive_item",keys)
        save("all_positive_degree",degree.astype("i4"))
        unique=np.union1d(np.unique(np.load(tmp/"pos.npy")),np.unique(np.load(tmp/"neg.npy")))
        save("item",unique)
        report["unique_pair_items"]=len(unique)
        for f in tmp.iterdir():
            f.replace(CACHE/f.name)
        metadata=json.dumps(report, indent=2)+"\n"
        for dest in [HERE/"dataset.json",CACHE/"dataset.json"]:
            t=dest.with_suffix(".partial"); t.write_text(metadata);t.replace(dest)
    print({k:v for k,v in report.items() if k not in ("files","sample_raw_replay")},flush=True)


if __name__=="__main__":
    main()
