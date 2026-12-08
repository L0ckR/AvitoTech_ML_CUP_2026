"""Replay order votes for a sample of query listings, cross-checking raw source slots and buyer IDs."""

import json
import numpy as np
import polars as pl
from .stage import WORK, HERE, SHARED, FILES
from .fit import DTYPE


def main():
    terms = np.load(SHARED / "terms.npy")
    off = np.fromfile(WORK / "offset.bin", "i4")
    hist = np.memmap(WORK / "postings.bin", dtype=DTYPE, mode="r")
    q = pl.read_parquet(
        WORK / "query.parquet",
        columns=["q", "split", "item_id", "term"],
    )
    data = np.fromfile(WORK / "vote.bin", "f4").reshape(-1, 10)
    rng = np.random.default_rng(17341)
    groups = q["q"].to_numpy()
    cand = q["term"].to_numpy()
    docs = []
    dist = {}
    for split in ["held", "val"]:
        choose = (q["split"].to_numpy() == split) & (data[:, 0] >= 1)
        examples = rng.choice(np.flatnonzero(choose), size=64, replace=False)
        err = 0.0
        for j in examples:
            qq = groups[j]
            term = cand[j]
            g = np.arange(*np.searchsorted(groups, [qq, qq + 1]))
            ti = cand[g]
            rr = hist[off[term] : off[term + 1]]
            hd = rr["doc"]
            score = np.zeros((2, 4), "f8")
            w = np.zeros_like(score)
            group = {}
            for peer in ti:
                if peer < 0 or peer == term or off[peer + 1] - off[peer] > 3000:
                    continue
                hv = hist[off[peer] : off[peer + 1]]
                if not len(hv):
                    continue
                a = np.searchsorted(hv["doc"], hd).clip(max=len(hv) - 1)
                for i in np.flatnonzero(hd == hv["doc"][a]):
                    group.setdefault(i, []).append(hv[a[i]])
            triple = 0
            for i, partners in group.items():
                u = rr[i]
                if len(partners) >= 2:
                    triple += 1
                for arm, col in enumerate(["actual", "permuted"]):
                    for b in partners:
                        d = float(u[col]) - float(b[col])
                        expected = float(u["usual"]) - float(b["usual"])
                        m = np.array(
                            [
                                1.0,
                                1.0,
                                float(len(partners) >= 2),
                                np.exp(-abs(d) / 0.12),
                            ]
                        ) / len(partners)
                        s = np.sign(d) - np.tanh(expected / 0.23)
                        score[arm] += m * np.array([d - expected, s, s, d - expected])
                        w[arm] += m
                if len(docs) < 36:
                    docs.append((int(u["doc"]), int(term), float(u["actual"])))
            expect = np.r_[len(group), triple, (score / (w + 2)).ravel()]
            err = max(err, float(np.max(abs(expect - data[j]))))
        assert err < 3e-5, err
        dist[split] = dict(replayed=len(examples), max_error=err)
    # Independently confirm representative donor order labels in the original shards.
    donor = pl.read_parquet(SHARED / "donors.parquet").sort("doc")
    docs = list(dict.fromkeys(docs))
    wanted = donor["feed_id"].to_numpy()[[a for a, b, c in docs]]
    source = {int(feed): [] for feed in wanted}
    for f, (_, t, p) in zip(wanted, docs):
        source[int(f)].append((int(terms[t]), p))
    count = 0
    rawerr = 0.0
    for path in FILES:
        rows = (
            pl.scan_parquet(path)
            .filter(pl.col("feed_id").is_in(pl.Series(wanted).implode()))
            .select("feed_id", "pos", "item_id")
            .collect()
        )
        for ff, pp, ii in rows.iter_rows():
            pp = np.asarray(pp)
            ii = np.asarray(ii)
            last = max(1, pp.max())
            for it, p in source[ff]:
                got = 1 - pp[ii == it].min() / last
                rawerr = max(rawerr, float(abs(got - p)))
                count += 1
    assert rawerr < 1e-6 and count == len(docs)
    dist["raw_source"] = dict(checked=count, max_abs_rank_error=rawerr)
    (HERE / "audit.json").write_text(json.dumps(dist, indent=2) + "\n")
    print(dist)


if __name__ == "__main__":
    main()
