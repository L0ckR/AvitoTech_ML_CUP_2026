"""Recompute native cosine, history and item features without the accelerated extractor."""

import json
import numpy as np
from .stage import HERE, WORK, CHOICE, PARTS, RAW_VAL, RAW_TRAIN, embeddings


def check(split):
    rng = np.random.default_rng(473749)
    with np.load(PARTS[split]) as z:
        if split == "val":
            ix = z["cand_idx"]
            group = z["cat"]
            fields = z["raw"]
            offset = z["offset"]
            n = np.diff(offset)
            lookup = None
        else:
            sample = z["mask"][:8192]
            n = sample.sum(1)
            offset = np.r_[0, n.cumsum()]
            order = np.argsort(
                np.random.default_rng(712612).random(sample.shape, dtype="f4")
                + 2 * (~sample),
                axis=1,
            )
            ix = z["cand_idx"][:8192]
            group = z["cat"][:8192]
            fields = z["raw"][:8192]
            lookup = order
        h = z["hist_idx"][: len(n)]
        hc = z["hcat"][: len(n)]
        ty = z["htype"][: len(n)]
        so = z["hsource"][: len(n)]
        us = z["user"][: len(n)]
    bank = embeddings(RAW_VAL if split == "val" else RAW_TRAIN)
    projection = np.load(WORK / "projection.npy").astype(float)
    result = np.load(WORK / split / "x.npy", mmap_mode="r")
    count = 0
    errors = []
    for q in rng.choice(len(n), 160, replace=False):
        j = rng.integers(n[q])
        r = offset[q] + j
        k = r if lookup is None else (q, lookup[q, j])
        cand = ix[k]
        cat = group[k]
        v = np.asarray(bank[cand], float) if cand >= 0 else np.zeros(128)
        length = np.linalg.norm(v)
        unit = v / max(1.0, length)
        uu = us[q].astype(float)
        uu /= max(1.0, np.linalg.norm(uu))
        hi = h[q]
        good = hi >= 0
        hv = bank[hi.clip(0)].astype(float)
        norm = np.linalg.norm(hv, axis=1)
        good &= norm > 0
        sims = (hv / np.maximum(norm[:, None], 1)) @ unit
        catmatch = good & (hc[q] == cat)
        view = (ty[q] == 1) & (so[q] == 1)
        recent = good & (np.arange(32) < 4)

        def mx(mask):
            return sims[mask].max() if mask.any() else -1.1

        def avg(mask):
            return sims[mask].mean() if mask.any() else 0.0

        top = np.sort(sims[good])[::-1]
        top = np.r_[top, [-1.1] * 3]
        at = int(np.argmax(np.where(good, sims, -np.inf))) if good.any() else -1
        age_weight = 1 / (1 + np.arange(32)[good])
        cp = projection @ unit / 64
        up = projection @ uu / 64
        features = [
            *fields[k],
            cat,
            good.sum(),
            (view & good).sum(),
            cand >= 0,
            length,
            unit @ uu,
            *top[:3],
            avg(good),
            sims[good].std() if good.any() else 0.0,
            at,
            ty[q, at] if at >= 0 else -1,
            so[q, at] if at >= 0 else -1,
            at >= 0 and hc[q, at] == cat,
            mx(catmatch),
            avg(catmatch),
            catmatch.sum(),
            np.flatnonzero(catmatch)[0] if catmatch.any() else 32,
            mx(recent),
            avg(recent),
            mx(good & (np.arange(32) >= 4) & (np.arange(32) < 12)),
            mx(good & (np.arange(32) >= 12)),
            mx(good & view),
            mx(good & (ty[q] > 1)),
            mx(good & (so[q] > 1)),
            (sims[good] >= 0.8).sum(),
            np.average(sims[good], weights=age_weight) if good.any() else 0.0,
            top[0] - top[1] if good.sum() > 1 else 0.0,
            top[0] - mx(catmatch) if catmatch.any() else 0.0,
            mx(recent) - mx(good & (np.arange(32) >= 12))
            if recent.any() and np.any(good & (np.arange(32) >= 12))
            else 0.0,
            hc[q, 0],
            hc[q, 1],
            ty[q, 0],
            so[q, 0],
            *cp,
            *(cp * up),
        ]
        diff = np.asarray(features) - result[r]
        errors.append(np.max(np.abs(diff)))
        np.testing.assert_allclose(features, result[r], atol=2e-5, rtol=2e-6)
        count += 1
    return dict(rows=count, fields=len(features), max_error=float(max(errors)))


def main():
    out = {s: check(s) for s in ["old", "added", "val"]}
    print(out)
    (HERE / "feature-audit.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
