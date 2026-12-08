"""Build paired, historical buyer matrices on a label-independent anchor vocabulary."""

from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-paired-market-views")
STAGE = Path("/tmp/avito-sequential-transducer")
COHORT = Path("/tmp/avito-exact-coexposure-contrast")
ARCHIVE = Path("/tmp/avito-metric-policy/data.npz")
WORDS = 65536


def save(name, obj):
    (HERE / f"{name}.json").write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n"
    )


def hash64(x):
    z = np.asarray(x, dtype="u8").copy()
    z ^= z >> np.uint64(30)
    z *= np.uint64(0xBF58476D1CE4E5B9)
    z ^= z >> np.uint64(27)
    z *= np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def anchors():
    hist = Path("/tmp/avito-cross-category-audience")
    counts = np.load(hist / "counts.npy", mmap_mode="r")
    lm = np.load(hist / "landmarks.npy")
    selected = np.sort(lm[np.lexsort((lm, -counts[lm]))[:WORDS]])
    assert len(selected) == WORDS and selected.min() > 0
    return selected


def read(p, k):
    return np.load(p / (k + ".npy"), mmap_mode="r")


def matrix(split, view):
    pack = WORK / f"{split}-{view}.npz"
    with np.load(pack) as z:
        indices = z["indices"]
        ptr = z["ptr"]
    return csr_matrix(
        (np.ones(len(indices), dtype="f4"), indices, ptr), shape=(len(ptr) - 1, WORDS)
    )


def build(split, words, requested=None, name=None):
    if name is None:
        name = split
    if requested is not None:
        feeds = requested
    elif split == "train":
        feeds = read(COHORT, "source-feed")
    elif split == "val":
        with np.load(ARCHIVE) as z:
            feeds = z["f"][z["off"][:-1]]
    else:
        feeds = np.sort(
            np.concatenate(
                [
                    read(p, "feed")
                    for p in sorted((STAGE / split).glob("[0-9][0-9][0-9]"))
                ]
            )
        )
    loc = np.full(int(feeds.max()) + 1, -1, "i4")
    loc[feeds] = np.arange(len(feeds), dtype="i4")
    word_ix = np.full(int(words.max()) + 1, -1, "i4")
    word_ix[words] = np.arange(len(words), dtype="i4")
    views = {"shown": [], "demand": []}
    dom = np.full(len(feeds), -1, "i2")
    seen = np.zeros(len(feeds), bool)
    for part, p in enumerate(sorted((STAGE / split).glob("[0-9][0-9][0-9]"))):
        feed = read(p, "feed")
        person = loc[feed.clip(0, len(loc) - 1)].copy()
        person[feed >= len(loc)] = -1
        use = person >= 0
        assert not seen[person[use]].any()
        seen[person[use]] = True
        sizes = read(p, "size")
        who = np.repeat(np.arange(len(feed), dtype="i4"), sizes)
        cats = read(p, "cat").astype("i4")
        assert cats.min() >= 0 and cats.max() < 128
        cnt = np.bincount(who * 128 + cats, minlength=len(feed) * 128).reshape(-1, 128)
        dom[person[use]] = cnt.argmax(1)[use]
        hist = read(p, "hid")[use]
        lengths = read(p, "hlen")[use]
        exists = np.arange(hist.shape[1]) < lengths[:, None]
        for key, ids, docs in (
            ("demand", hist[exists], np.repeat(person[use], lengths)),
            ("shown", read(p, "iid"), person[who]),
        ):
            term = word_ix[ids.clip(0, len(word_ix) - 1)]
            ok = (ids > 0) & (ids < len(word_ix)) & (term >= 0) & (docs >= 0)
            packed = (docs[ok].astype("u8") << np.uint64(16)) | term[ok].astype("u8")
            views[key].append(np.unique(packed))
    assert seen.all() and (dom >= 0).all()
    np.save(WORK / f"{name}-dom.npy", dom)
    np.save(WORK / f"{name}-feed.npy", feeds)
    stats = {}
    for key in list(views):
        packed = np.concatenate(views.pop(key))
        packed.sort()
        assert np.all(packed[1:] > packed[:-1])
        ix = (packed & 65535).astype("i4")
        counts = np.bincount(
            (packed >> np.uint64(16)).astype("i4"), minlength=len(feeds)
        )
        ptr = np.r_[0, counts.cumsum()].astype("i4")
        assert ptr[-1] == len(ix)
        np.savez(WORK / f"{name}-{key}.npz", indices=ix, ptr=ptr)
        stats[key] = dict(edges=len(ix), buyers_with_anchor=int((counts > 0).sum()))
    return dict(feeds=len(feeds), **stats)


def main():
    WORK.mkdir(exist_ok=True)
    words = anchors()
    np.save(WORK / "words.npy", words)
    report = {}
    for split in ("val", "train"):
        report[split] = build(split, words)
        print(split, report[split], flush=True)
    save("stage", report)


if __name__ == "__main__":
    main()
