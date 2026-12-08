"""Frozen past-exposure audiences, with leave-one-user-out and conditional placebos."""

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))
from compare_substitutes import (
    FIT_END,
    TUNE_END,
    midrank,
    paired_bootstrap,
    sign_p,
    vectors,
)

TRAIN = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
VAL = Path("/tmp/avito-model-plan/real_val")
TEST = Path("/tmp/avito-ml-cup-2026/neural-raw/test")
PREP = Path("/tmp/avito-ml-cup-2026/prep-r01-output/features/train")
MAX_CAT = 128
STRIDE = 2**32


def keys(item, cat):
    return item.astype(np.int64) * MAX_CAT + cat


def matched(sorted_values, query):
    index = np.minimum(np.searchsorted(sorted_values, query), len(sorted_values) - 1)
    return index, sorted_values[index] == query


def normalize(x):
    return x / np.maximum(1e-12, np.linalg.norm(x, axis=-1, keepdims=True))


class Counts:
    """Item group -> distinct past users, optionally with one source vector per user."""

    def __init__(self, triples, with_vectors):
        counts = (
            triples.group_by("itemcat").len().filter(pl.col("len") >= 3).sort("itemcat")
        )
        self.items = counts["itemcat"].to_numpy()
        self.n = counts["len"].to_numpy().astype(np.int64)
        numbered = counts.select("itemcat").with_row_index("group")
        members = triples.join(numbered, on="itemcat", how="inner").sort(
            ["group", "user_id"]
        )
        group = members["group"].to_numpy().astype(np.int64)
        self.members = group * STRIDE + members["user_id"].to_numpy()
        self.member_rows = members["row"].to_numpy() if with_vectors else None

    def leave_one_out(self, group, user):
        pos, found = matched(self.members, group * STRIDE + user)
        return self.n[group] - found, pos, found

    def lookup(self, item, cat, user, user_ok):
        group, hit = matched(self.items, keys(item, cat))
        n, pos, found = self.leave_one_out(group, user)
        return group, (hit & user_ok & (n >= 3)), n, pos, found


def sum_votes(groups, rows, bank, n):
    total = np.zeros((n, bank.shape[1]), dtype=np.float32)
    for start in range(0, len(rows), 16384):
        sl = slice(start, start + 16384)
        np.add.at(total, groups[sl], bank[rows[sl]])
    return total


class Audiences(Counts):
    def __init__(self, raw):
        bank = np.ascontiguousarray(
            raw["user_embedding"].explode().to_numpy().reshape(len(raw), 128), dtype="f"
        )
        valid = (raw["user_id"].to_numpy() > 0) & bank.any(1)
        self.bank = normalize(bank)
        exposures = (
            raw.with_row_index("row")
            .filter(pl.Series(valid))
            .select("row", "user_id", "item_id", "category_id")
            .explode("item_id", "category_id")
            .filter((pl.col("item_id") > 0) & (pl.col("category_id") > 0))
        )
        first_cat = (
            exposures.group_by("category_id", "user_id")
            .agg(pl.col("row").min())
            .sort("category_id", "user_id")
        )
        c = first_cat["category_id"].to_numpy().astype(np.int64)
        self.cat_counts = np.bincount(c, minlength=MAX_CAT)
        self.cat_keys = c * STRIDE + first_cat["user_id"].to_numpy()
        self.cat_rows = first_cat["row"].to_numpy()
        self.cat_sum = sum_votes(c, self.cat_rows, self.bank, MAX_CAT)
        triples = (
            exposures.select(
                (
                    pl.col("item_id").cast(pl.Int64) * MAX_CAT + pl.col("category_id")
                ).alias("itemcat"),
                "user_id",
                "row",
            )
            .group_by("itemcat", "user_id")
            .agg(pl.col("row").min())
        )
        super().__init__(triples, True)
        self.sums = sum_votes(
            self.members // STRIDE, self.member_rows, self.bank, len(self.n)
        )
        rng = np.random.default_rng(20261118)
        self.donor = np.arange(len(self.n))
        strata = (self.items % MAX_CAT) * 3 + np.digitize(self.n, [5, 10])
        for stratum in np.unique(strata):
            ids = rng.permutation(np.flatnonzero(strata == stratum))
            self.donor[ids] = np.roll(ids, 1)
        self.source_summary = {
            "feeds": len(raw),
            "feeds_known_user_nonzero_vector": int(valid.sum()),
            "unique_itemcat_user_pairs": len(triples),
            "item_category_profiles_ge_three": len(self.n),
            "singleton_placebo_stratum_items": int(
                (self.donor == np.arange(len(self.n))).sum()
            ),
            "source_time": [raw["timestamp"].min(), raw["timestamp"].max()],
        }

    def signals(self, item, cat, user, q):
        group, covered, n, _, _ = self.lookup(item, cat, user, user > 0 and q.any())
        ix = np.flatnonzero(covered)
        if not len(ix):
            return covered, np.zeros((2, len(item))), n
        catq = cat[ix]
        idx, seen = matched(self.cat_keys, catq.astype(np.int64) * STRIDE + user)
        mu = (self.cat_sum[catq] - seen[:, None] * self.bank[self.cat_rows[idx]]) / (
            self.cat_counts[catq] - seen
        )[:, None]
        current = normalize(q[None, :] - mu)
        original = group[ix]
        placebo = self.donor[original].copy()
        # Self-removal can take a 3-vote donor down to two. Its orbit includes
        # the eligible original profile and therefore always terminates.
        while True:
            invalid = self.leave_one_out(placebo, user)[0] < 3
            if not invalid.any():
                break
            placebo[invalid] = self.donor[placebo[invalid]]
        signals = np.zeros((2, len(item)))
        for j, groups in enumerate((original, placebo)):
            cnt, member, own = self.leave_one_out(groups, user)
            centroid = (
                self.sums[groups] - own[:, None] * self.bank[self.member_rows[member]]
            ) / cnt[:, None]
            signals[j, ix] = (
                (normalize(centroid - mu) * current).sum(1) * n[ix] / (n[ix] + 10)
            )
        return covered, signals, n


def get64():
    files = sorted(PREP.glob("*.parquet"))
    source = pl.scan_parquet(files)
    details = source.select(
        pl.col("timestamp").min().alias("min"),
        pl.col("timestamp").max().alias("max"),
        pl.col("feed_id").n_unique().alias("feeds"),
    ).collect()
    triples = (
        source.filter(
            (pl.col("item_id") > 0)
            & (pl.col("category_id") > 0)
            & (pl.col("user_id") > 0)
        )
        .select(
            (pl.col("item_id").cast(pl.Int64) * MAX_CAT + pl.col("category_id")).alias(
                "itemcat"
            ),
            "user_id",
        )
        .unique()
        .collect(engine="streaming")
    )
    table = Counts(triples, False)
    return table, {
        "source_time": [details["min"][0], details["max"][0]],
        "feeds": details["feeds"][0],
        "shards": len(files),
        "unique_itemcat_user_pairs": len(triples),
        "item_category_profiles_ge_three": len(table.n),
    }


def rerank(base, y, signal, ok):
    score = base + 0.05 * midrank(signal, ok)
    order = np.lexsort((-base, -score))
    return y[order]


def ideal_within(y, covered):
    out = y.copy()
    out[covered] = np.sort(y[covered])[::-1]
    return out


def run():
    raw = pl.read_parquet(
        sorted((TRAIN / "impressions").glob("*.parquet")),
        columns=[
            "feed_id",
            "timestamp",
            "user_id",
            "user_embedding",
            "category_id",
            "item_id",
        ],
    ).sort("timestamp", "feed_id")
    tables = Audiences(raw)
    print("raw indexed", tables.source_summary, flush=True)
    upper, details64 = get64()
    print("prepared indexed", details64, flush=True)
    assert (
        max(tables.source_summary["source_time"][1], details64["source_time"][1])
        < FIT_END
    )
    base = pl.read_parquet(
        ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet"
    ).sort("feed_id", "score", descending=[False, True])
    base_ids, starts, ns = np.unique(
        base["feed_id"].to_numpy(), return_index=True, return_counts=True
    )
    slices = dict(zip(base_ids, zip(starts, ns)))
    base_items, base_scores, base_y = (
        base[k].to_numpy() for k in ("item_id", "score", "target")
    )
    rows = {"early": [], "late": [], "test": []}
    emb = np.memmap(VAL / "data.memmap", dtype="int8", mode="r").reshape(-1, 128)
    for root in (VAL, TEST):
        columns = [
            "feed_id",
            "timestamp",
            "item_id",
            "category_id",
            "user_id",
            "user_embedding",
        ]
        if root == VAL:
            columns += ["target", "item_id__embedding_idx"]
        for p in sorted((root / "impressions").glob("*.parquet")):
            frame = pl.read_parquet(p, columns=columns)
            if root == VAL:
                frame = frame.filter(pl.col("timestamp") > FIT_END)
            for row in frame.iter_rows(named=True):
                fid, user = row["feed_id"], row["user_id"]
                assert row["timestamp"] > max(
                    tables.source_summary["source_time"][1], details64["source_time"][1]
                )
                q = normalize(np.array(row["user_embedding"], dtype="f"))
                item, cat = (
                    np.asarray(row[k], dtype=np.int64)
                    for k in ("item_id", "category_id")
                )
                q_ok = user > 0 and q.any()
                _, ok64, n64, _, _ = upper.lookup(item, cat, user, q_ok)
                if root == TEST:
                    _, ok, n, _, _ = tables.lookup(item, cat, user, q_ok)
                else:
                    ok, signals, n = tables.signals(item, cat, user, q)
                rec = {
                    "rows": len(item),
                    "id": fid,
                    "cluster": user if user > 0 else -1 - fid,
                    "covered16": int(ok.sum()),
                    "covered64": int(ok64.sum()),
                    **{
                        f"bin_{lo}": int((ok & (n >= lo) & (n < hi)).sum())
                        for lo, hi in [(3, 5), (5, 10), (10, np.inf)]
                    },
                }
                if root == TEST:
                    rows["test"].append(rec)
                    continue
                left, size = slices[fid]
                sl = slice(left, left + size)
                ix = np.argsort(item)[np.searchsorted(np.sort(item), base_items[sl])]
                assert np.array_equal(item[ix], base_items[sl])
                y = np.asarray(row["target"])[ix]
                assert np.array_equal(y, base_y[sl])
                ok, ok64, signals, n = ok[ix], ok64[ix], signals[:, ix], n[ix]
                cosine, available = vectors(
                    np.asarray(row["item_id__embedding_idx"])[ix], emb
                )
                base_pct = (base_scores[sl].astype(float) - 0.5) / len(y)
                assert np.all(np.diff(base_pct) < 0)
                discount = 1 / np.log2(2 + np.arange(len(y)))
                idcg = discount[: y.sum()].sum()
                outputs = [
                    y,
                    rerank(base_pct, y, signals[0], ok),
                    rerank(base_pct, y, signals[1], ok),
                    rerank(base_pct, y, n, ok),
                    rerank(base_pct, y, cosine @ q, ok & available),
                    ideal_within(y, ok),
                    ideal_within(y, ok64),
                ]
                for name, ordered in zip(
                    (
                        "base",
                        "audience",
                        "placebo",
                        "freq",
                        "cos",
                        "oracle16",
                        "oracle64",
                    ),
                    outputs,
                ):
                    rec[name] = float(discount @ ordered / idcg) if idcg else 1.0
                for lo, hi in [(3, 5), (5, 10), (10, np.inf)]:
                    subset = ok & (n >= lo) & (n < hi)
                    ysub = rerank(base_pct, y, signals[0], subset)
                    rec[f"ndcg_bin_{lo}"] = (
                        float(discount @ ysub / idcg) if idcg else 1.0
                    )
                rec.update(
                    positives=int(y.sum()),
                    pos16=int(y[ok].sum()),
                    pos64=int(y[ok64].sum()),
                )
                label = "early" if row["timestamp"] <= TUNE_END else "late"
                rows[label].append(rec)
    out = {
        "raw": tables.source_summary,
        "prepared_upper_bound": details64,
        "splits": {},
    }
    ps = []
    for name, records in rows.items():
        df = pl.DataFrame(records).sort("id")
        rec = {"feeds": len(df), "candidate_rows": df["rows"].sum(), "counts": {}}
        for label in (16, 64):
            c = df[f"covered{label}"]
            data = {
                "candidates": c.sum(),
                "candidate_fraction": c.sum() / df["rows"].sum(),
                "feeds": int((c > 0).sum()),
                "feed_fraction": float((c > 0).mean()),
                "feeds_with_at_least_two": int((c >= 2).sum()),
            }
            if name != "test":
                data["positive_fraction"] = (
                    df[f"pos{label}"].sum() / df["positives"].sum()
                )
                data["positive_count"] = df[f"pos{label}"].sum()
                data["oracle_reorder_covered_positions_only_delta"] = (
                    df[f"oracle{label}"] - df["base"]
                ).mean()
            rec["counts"][str(label)] = data
        rec["candidate_counts_by_item_user_count"] = {
            str(lo): df[f"bin_{lo}"].sum() for lo in (3, 5, 10)
        }
        if name != "test":
            rec["ndcg"] = {
                k: df[k].mean() for k in ("base", "audience", "placebo", "freq", "cos")
            }
            anchor = {"early": 0.3786964730277443, "late": 0.37923958770993094}[name]
            assert abs(rec["ndcg"]["base"] - anchor) < 1e-10
            rec["delta_patch_restricted_to_count_bin"] = {
                str(lo): (df[f"ndcg_bin_{lo}"] - df["base"]).mean() for lo in (3, 5, 10)
            }
            for reference in ("base", "placebo", "freq", "cos"):
                d = (df["audience"] - df[reference]).to_numpy()
                values = paired_bootstrap(d, df["cluster"].to_numpy())
                values["p_one_sided"] = sign_p(d, df["cluster"].to_numpy())
                rec["vs_" + reference] = values
                if reference in ("base", "placebo"):
                    ps.append(values["p_one_sided"])
        out["splits"][name] = rec
    out["replicated_against_base_and_placebo_max_p"] = max(ps)
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n")
    print("completed", flush=True)


if __name__ == "__main__":
    run()
