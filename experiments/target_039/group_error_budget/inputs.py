"""Recreate original r02 ranks and fixed category × first SID on the blinded roster."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from experiments.neural_fulltrain_20261117.compare import digest, ordinal
from experiments.target_039.audience_item_response.calibrate import ARCHIVE
from experiments.target_039.intent_switch.features import CATEGORY, ID, IX, flattened
from experiments.target_039.intent_switch.teacher import BOOK, K, NODES, VAL, load_vectors
from experiments.target_039.learner.fit import FIT_END, TUNE_END
from experiments.target_039.old_interest_tenth.features import CANDIDATES

HERE = Path(__file__).resolve().parent
DEFAULT = Path("/tmp/avito-group-error-budget/groups.parquet")
KEYS = ["feed_id", "item_id"]
UNKNOWN_CATEGORY = NODES + NODES // K


def check_original_ranks(roster):
    feeds = roster.group_by("feed_id").agg(
        pl.len().alias("n"), pl.col("rank").min().alias("lo"), pl.col("rank").max().alias("hi"),
        pl.col("rank").n_unique().alias("unique"), pl.col("feed_size").first().alias("size"))
    if feeds.filter((pl.col("lo") != 1) | (pl.col("hi") != pl.col("n")) |
                    (pl.col("unique") != pl.col("n")) | (pl.col("size") != pl.col("n"))).height:
        raise ValueError("Incomplete source rank permutation")
    held = roster.filter(pl.col("wave") > 0)
    base = pl.read_parquet(ARCHIVE, columns=[*KEYS, "score"]).with_columns(pl.col(KEYS).cast(pl.Int64)).sort(KEYS)
    if not base.select(KEYS).equals(held.select(KEYS)):
        raise ValueError("Held candidate keys differ from archived ensemble")
    rebuilt = ordinal(base["feed_id"].to_numpy(), base["item_id"].to_numpy(), base["score"].to_numpy())
    np.testing.assert_array_equal(held["rank"].to_numpy(), held["feed_size"].to_numpy()+1-rebuilt)
    time = roster["timestamp"].to_numpy()
    np.testing.assert_array_equal(roster["wave"], np.where(time<=FIT_END,0,np.where(time<=TUNE_END,1,2)))


def materialize(output):
    previous = json.loads((HERE.parent / "old_interest_duel/inputs.json").read_text())
    previous_book = json.loads((HERE.parent / "intent_switch/production.json").read_text())["codebook_sha256"]
    hashes = {"masked_roster": digest(CANDIDATES), "r02_archive": digest(ARCHIVE), "codebook": digest(BOOK)}
    if hashes != {"masked_roster": previous["candidates_sha256"], "r02_archive": previous["sources"]["r02_archive"],
                  "codebook": previous_book}:
        raise ValueError("Changed source files")
    roster = pl.read_parquet(CANDIDATES, columns=[*KEYS, "wave", "rank", "category_id", "timestamp", "feed_size"]).sort(KEYS)
    check_original_ranks(roster)
    feed_ids = roster["feed_id"].unique().cast(pl.Int32)
    centers = np.load(BOOK)["first"]
    matrix = load_vectors(VAL)
    shards = sorted((VAL/"impressions").glob("*.parquet"))
    pieces = []
    for shard in shards:
        raw = (pl.scan_parquet(shard).select("feed_id",ID,CATEGORY,IX)
               .filter(pl.col("feed_id").is_in(feed_ids.implode())).collect())
        if raw.is_empty():
            continue
        bounds, items, nodes = flattened(raw,"",matrix,centers)
        category = raw[CATEGORY].explode(empty_as_null=False).to_numpy().astype(np.int32)
        has_sid = nodes >= 0
        known_category = (category >= 0) & (category < NODES // K)
        groups = np.where(has_sid, nodes, np.where(known_category,NODES+category,UNKNOWN_CATEGORY)).astype(np.int32)
        pieces.append(pl.DataFrame({"feed_id": np.repeat(raw["feed_id"].to_numpy(),np.diff(bounds)).astype(np.int64),
                                    "item_id":items.astype(np.int64), "raw_category":category,
                                    "group_key":groups, "has_sid":has_sid}))
    groups = pl.concat(pieces).sort(KEYS)
    if not groups.select(KEYS).equals(roster.select(KEYS)):
        raise ValueError("Official data and masked candidate roster differ")
    np.testing.assert_array_equal(groups["raw_category"],roster["category_id"])
    result = roster.select(*KEYS,"category_id","rank","wave").hstack(groups.select("group_key","has_sid"))
    by_wave = result.group_by("wave").agg(
        pl.len().alias("candidates"), pl.col("feed_id").n_unique().alias("feeds"),
        (~pl.col("has_sid")).sum().alias("missing_sid"),(pl.col("group_key")==UNKNOWN_CATEGORY).sum().alias("unknown_category"),
        pl.col("group_key").n_unique().alias("groups")).sort("wave")
    if by_wave["candidates"].to_list() != [726714,202266,459944] or by_wave["feeds"].to_list() != [7533,2069,4811]:
        raise ValueError("Unexpected randomized wave sizes")
    output.parent.mkdir(parents=True,exist_ok=True)
    stage = output.with_suffix(".partial")
    result.write_parquet(stage,compression="zstd")
    stage.replace(output)
    report = {"source_sha256":hashes,"output_sha256":digest(output),"shards":len(shards),
              "key_fields":KEYS,"rank_definition":"1 = best, same original r02; grouped OOF on wave 0; archive checked by key on waves 1 and 2.",
              "definition":"Valid groups are category*64+first code, as in intent_switch. Missing or zero vectors yield 3456+category. A category outside the codebook range gets one separate unknown group 3510.",
              "blind_source_fields":["feed_id",ID,CATEGORY,IX],"waves":by_wave.to_dicts()}
    (HERE/"inputs.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    materialize(parser.parse_args().output)
