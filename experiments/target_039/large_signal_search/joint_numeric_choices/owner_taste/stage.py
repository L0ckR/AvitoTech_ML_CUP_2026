"""Build a displayed-choice panel from disjoint triplets fixed before reading labels."""
import json
from pathlib import Path

import numpy as np
from ...sequential_transducer.data import ROOT, parts

HERE = Path(__file__).resolve().parent
CACHE = Path("/tmp/avito-joint-numeric-owner")
CUT = 1789603200
MAX_CAT = 54
SEED = 198147


def load(path, name):
    return np.load(path / (name + ".npy"), mmap_mode="r")


def read_context(folder):
    size = load(folder, "size")
    off = load(folder, "offset")
    raw = load(folder, "x")
    cat = load(folder, "cat").astype("i4")
    group = np.repeat(np.arange(len(size), dtype="i4"), size)
    assert cat.max() < MAX_CAT
    hist = np.bincount(group * MAX_CAT + cat, minlength=len(size)*MAX_CAT).reshape(-1, MAX_CAT)
    mean = np.add.reduceat(raw, off[:-1], axis=0) / size[:, None]
    second = np.add.reduceat(raw*raw, off[:-1], axis=0) / size[:, None]
    context = np.column_stack((np.sqrt(hist / size[:, None]), mean, np.sqrt((second-mean**2).clip(0)), np.log1p(size)/5))
    assert np.isfinite(context).all()
    return context.astype("f4"), hist.argmax(1)*4 + np.searchsorted([23,50,119], size)


def mix(ids):
    return np.asarray(ids, dtype="u8") * np.uint64(11400714819323198485)


def extract(folder, official):
    size = load(folder, "size")
    uid = load(folder, "uid")
    time = load(folder, "timestamp")
    feed = load(folder, "feed")
    split = (mix(uid) >> np.uint64(61)) == 0
    # Disjoint buyer hash roles and strictly separated times in production.
    allowed = (uid>0) & ~official[uid] & (((time<CUT)&~split) | ((time>=CUT)&split))
    off = load(folder, "offset")
    group = np.repeat(np.arange(len(size)),size)
    pos = load(folder, "pos").astype("i4")
    order = np.lexsort((pos, group))
    phase = (mix(feed) >> np.uint64(32)) % np.uint64(3)
    local = np.arange(len(pos)) - np.repeat(off[:-1],size)
    left = np.flatnonzero(allowed[group] & (local % 3 == phase[group]) & (local+2 < size[group]))
    tri = order[left[:,None] + np.arange(3)]
    ok = (np.diff(pos[tri],axis=1)==1).all(1)
    target = load(folder, "target")[tri]
    ok &= (target.sum(1)==1)
    ids = group[left[ok]]
    rng = np.random.default_rng(SEED+int(folder.name))
    pick = np.lexsort((rng.random(len(ids)), ids))
    first = pick[np.r_[True,np.diff(ids[pick])!=0]]
    ids = ids[first]
    tri = tri[ok][first]
    ctx, cell = read_context(folder)
    rank = load(folder, "rank2")[tri].astype("f4") / (2*size[ids,None,None])
    x = np.concatenate([load(folder,"x")[tri],rank],axis=2)
    return dict(feed=feed[ids], uid=uid[ids], time=time[ids], cell=cell[ids].astype("u2"),
                candidates=x.astype("f4"), label=target[ok][first].argmax(1).astype("i1"),
                user=load(folder,"user")[ids], context=ctx[ids])


def main():
    CACHE.mkdir(exist_ok=True)
    official_ids = np.unique(np.concatenate([load(ROOT/s/f"{part:03}", "uid") for s in ("val","test") for part in parts(s)]))
    largest = max(load(ROOT/"train"/f"{p:03}", "uid").max() for p in parts("train"))
    exclude = np.zeros(max(largest,official_ids.max())+1,bool)
    exclude[official_ids] = True
    grouped = []
    for p in parts("train"):
        grouped.append(extract(ROOT/"train"/f"{p:03}",exclude))
    data = {k:np.concatenate([x[k] for x in grouped]) for k in grouped[0]}
    del grouped
    rng = np.random.default_rng(SEED)
    o = rng.permutation(len(data["uid"]))
    _, take = np.unique(data["uid"][o],return_index=True)
    use = o[take]
    old = use[data["time"][use]<CUT]
    late = use[data["time"][use]>=CUT]
    chosen = np.r_[rng.choice(old,min(600_000,len(old)),replace=False),rng.choice(late,min(80_000,len(late)),replace=False)]
    assert len(np.intersect1d(data["uid"][chosen],official_ids))==0
    report = dict(shards=len(parts("train")), known_official=int((official_ids>0).sum()), eligible_train=len(old),eligible_late=len(late), kept_train=int((data["time"][chosen]<CUT).sum()),kept_late=int((data["time"][chosen]>=CUT).sum()), candidate_columns=["raw_f1_to_f5","whole_feed_midranks_f1_to_f5"])
    for k,v in data.items():
        np.save(CACHE/f"{k}.npy",v[chosen])
    (HERE/"stage.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
