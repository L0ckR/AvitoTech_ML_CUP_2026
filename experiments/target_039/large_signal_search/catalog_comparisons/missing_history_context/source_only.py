"""Sensitivity using source coordinates and scales throughout, without fitting a split alignment."""

import numpy as np

from .direct import evaluate, features
from .fit import make_sham, sum_vectors, unit
from .stage import HERE, WORK, VAL, save
from ...market.graph import RAW_TRAIN, embeddings
from ...choice_expert.evaluate import FIT_END, TUNE_END


def stage():
    targets = np.load(WORK / "targets.npy")
    records = np.load(WORK / "records.npy", mmap_mode="r")
    categories = np.full(len(targets), -1, "i4")
    categories[records[:, 0]] = records[:, 4]
    table = embeddings(RAW_TRAIN)
    n, v, _ = sum_vectors(table, records, categories, len(targets), write_records=False)
    assert np.array_equal(n, np.load(WORK / "n-all.npy"))
    rng = np.random.default_rng(9125553)
    picked = rng.choice(len(records), size=65536, replace=False)
    ct = records[picked, 4]
    norm = np.linalg.norm(table[records[picked, 8]].astype("f4"), axis=1)
    length = np.full(128, np.median(norm), "f4")
    for c in np.unique(ct):
        if (ct == c).sum() >= 8:
            length[c] = np.median(norm[ct == c])
    report = {}
    for split in ("val", "test"):
        out = WORK / "strict" / split
        out.mkdir(exist_ok=True, parents=True)
        raw = WORK / split
        for prefix in ["", "masked-"] if split == "val" else [""]:
            ids = np.load(raw / (prefix + "items.npy"))
            j = np.searchsorted(targets, ids)
            support = n[j]
            cat = categories[j]
            assert (cat >= 0).all() and np.array_equal(cat, np.load(raw / (prefix + "cat.npy")))
            vec = v[j] * length[cat, None]
            sham, assigned, _ = make_sham(ids, cat, support, vec)
            assert np.array_equal(assigned, np.load(raw / (prefix + "sham_item.npy")))
            center = np.zeros_like(vec)
            for c in np.unique(cat):
                m = cat == c
                center[m] = unit(vec[m].sum(axis=0, dtype="f8") - vec[m]) * length[c]
            ref = unit(np.load(raw / (prefix + "real.npy")))
            report[split + "_" + (prefix or "genuine")] = {
                "items": len(ids),
                "min_same_item_direction_cos": float((unit(vec) * ref).sum(1).min()),
                "mean_same_item_direction_cos": float((unit(vec) * ref).sum(1).mean()),
            }
            for key, values in [
                ("items", ids),
                ("n_donors", support),
                ("cat", cat),
                ("real", vec),
                ("sham", sham),
                ("center", center),
            ]:
                p = out / (prefix + key + ".partial.npy")
                np.save(p, values)
                p.replace(out / (prefix + key + ".npy"))
    return report


def probe():
    root = WORK / "val"
    strict = WORK / "strict/val"
    data = np.load(WORK / "probe.npz")
    j, feed, t = data["rows"].T[:3]
    terms = np.load(root / "hist-items.npy")
    ids = np.load(root / "masked-items.npy")
    ref = np.load(root / "hist-idx.npy")[np.searchsorted(terms, ids)]
    bank = embeddings(VAL.parent)
    truth = unit(bank[ref[j]])
    native = {k: unit(np.load(strict / ("masked-" + k + ".npy")))[j] for k in ["real", "sham", "center"]}
    moved = np.load(root / "masked-sham_item.npy")[j] != ids[j]
    report = {}
    for kind, col in [("uniform", 0), ("closer_eight", 2)]:
        offers = data["offers"]
        delta = unit(bank[offers[:, col]]) - unit(bank[offers[:, col + 1]])
        gold = np.sign((truth * delta).sum(1))
        score = {k: np.sign((axis * delta).sum(1)) for k, axis in native.items()}
        for wave, m in [("early", (t > FIT_END) & (t <= TUNE_END)), ("late", t > TUNE_END)]:
            ok = m & moved & (gold != 0)
            report[kind + "_" + wave] = {
                k: float(np.mean((a[ok] == gold[ok]).astype("f8") + 0.5 * (a[ok] == 0)))
                for k, a in score.items()
            }
    return report


if __name__ == "__main__":
    report = stage()
    report["masked_accuracy"] = probe()
    save(HERE / "source-only.json", report)
    features.build(source_only=True)
    evaluate.main(source_only=True)
