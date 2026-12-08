"""Resume the archived r02 optimizer on matched real production batches."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from experiments.neural_fulltrain_20261117.compare import digest
from experiments.target_039.production_coverage.plan import INVENTORY, PREPARED, RAW, build_plan, read_metadata
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker
from neural_train import FIT_END, train_epoch


VAL = Path("/tmp/avito-model-plan/real_val/impressions")
RESUME = Path("/tmp/avito-fulltrain/results/train-r02/seed-666/pretrain-last.pt")
PRIORS = Path("solution/item_priors.parquet")
BATCH_SIZE = 8
ARMS = ("wide", "repeat")


def matched_batches(archive):
    sources = {path.name: path for path in sorted(RAW.glob("*.parquet")) if (PREPARED / path.name).is_file()}
    verified = json.loads(INVENTORY.read_text())
    if len(sources) != 16 or not sources.keys() <= verified.keys():
        raise ValueError("Expected all sixteen verified local raw and prepared shard pairs")
    randomized = pl.scan_parquet(sorted(VAL.glob("*.parquet")))
    first_randomized = randomized.select(pl.col("timestamp").min()).collect().item()
    held_users = randomized.filter((pl.col("timestamp") > FIT_END) & (pl.col("user_id") > 0)).select("user_id").unique().collect()
    users = pl.read_parquet(list(sources.values()), columns=["feed_id", "user_id"])
    metadata = read_metadata(sources, history_limit=archive["model_params"]["history_limit"])
    eligible_ids = users.join(held_users, on="user_id", how="anti").select("feed_id")
    eligible = metadata.join(eligible_ids, on="feed_id", how="semi")
    if metadata["timestamp"].max() >= first_randomized:
        raise ValueError("Source production shards must precede the first randomized feed")
    plan = build_plan(eligible, seed=archive["config"]["seed"], exposures=32, batch_size=BATCH_SIZE)
    needed = np.unique(np.concatenate([plan[arm][:2].ravel() for arm in ARMS]))
    selected = plan["quartets"].filter(pl.col("feed_id").is_in(pl.Series(needed).implode()))
    if len(selected) != 16 or not np.array_equal(plan["wide"][0], plan["repeat"][0]):
        raise ValueError("Expected one common batch and one paired distinct batch")

    records, inputs = {}, {}
    priors = pl.read_parquet(PRIORS)
    with TemporaryDirectory(prefix="avito-production-continuation-smoke-") as scratch:
        for part, group in selected.partition_by("part", as_dict=True).items():
            name, = part
            raw_source, feature_source = sources[name], PREPARED / name
            keep = group["feed_id"].implode()
            raw = Path(scratch) / name
            pl.scan_parquet(raw_source).filter(pl.col("feed_id").is_in(keep)).sink_parquet(raw)
            features = pl.scan_parquet(feature_source).filter(pl.col("feed_id").is_in(keep)).collect()
            data = FeedData(RAW.parent, files=[raw], features=features, prior_table=priors,
                            feature_names=archive["feature_names"], history_limit=archive["model_params"]["history_limit"])
            data.set_normalization(archive["normalization"])
            np.testing.assert_array_equal(np.sort(data.feeds["feed_id"].to_numpy()), np.sort(group["feed_id"].to_numpy()))
            for index, feed_id in enumerate(data.feeds["feed_id"]):
                inputs[feed_id] = data[index]
            records[name] = {"official_crc32": verified[name]["crc32"], "raw_sha256": digest(raw_source),
                             "prepared_sha256": digest(feature_source), "selected_feeds":len(data)}
    paired = {arm: [collate_feeds([inputs[feed_id] for feed_id in ids]) for ids in plan[arm][:2]] for arm in ARMS}
    for step in range(2):
        a, b = (paired[arm][step] for arm in ARMS)
        for name in ("candidate_padding", "history_padding"):
            if a[name].shape != b[name].shape:
                raise ValueError(f"Paired dropout input shapes differ for {name}")
        torch.testing.assert_close(a["candidate_padding"], b["candidate_padding"], rtol=0, atol=0)
        torch.testing.assert_close(a["target"].sum(1), b["target"].sum(1), rtol=0, atol=0)
    for name in paired["wide"][0]:
        torch.testing.assert_close(paired["wide"][0][name], paired["repeat"][0][name], rtol=0, atol=0)
    if np.intersect1d(plan["wide"][0], plan["wide"][1]).size:
        raise ValueError("Wide branch accidentally repeats a selected feed")
    np.testing.assert_array_equal(np.sort(plan["repeat"][0]), np.sort(plan["repeat"][1]))
    return paired, {"plan":plan["audit"], "inputs":records, "source_shards":len(sources),
                    "known_held_user_feeds_excluded":len(metadata)-len(eligible),
                    "first_randomized_timestamp":first_randomized}


def restored_branch(archive):
    model = HistoryRanker(**archive["model_params"])
    model.load_state_dict(archive["state_dict"], strict=True)
    position = torch.nn.Embedding(9, 1)
    position.load_state_dict(archive["position_bias_state"], strict=True)
    optimizer = torch.optim.AdamW([{"params":model.parameters()}, {"params":position.parameters()}])
    optimizer.load_state_dict(deepcopy(archive["optimizer"]))
    return model, position, optimizer


def check_equal_state(wide, repeat):
    for a, b in zip(wide[:2], repeat[:2], strict=True):
        for key, value in a.state_dict().items():
            torch.testing.assert_close(value, b.state_dict()[key], rtol=0, atol=0)
    a, b = (branch[2].state_dict() for branch in (wide, repeat))
    if a["param_groups"] != b["param_groups"] or a["state"].keys() != b["state"].keys():
        raise ValueError("Optimizer partitions differ")
    for key, state in a["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(value, b["state"][key][name], rtol=0, atol=0)


def smoke():
    archive = torch.load(RESUME, map_location="cpu", weights_only=True)
    if (archive["pretrain_epoch"], archive["config"]["seed"], archive["config"]["loss"]) != (1, 666, "listnet"):
        raise ValueError("Expected the original seed 666 production continuation archive")
    if len(archive["production"]["parts"]) != 512:
        raise ValueError("Continuation must start after the original full production pass")
    batches, report = matched_batches(archive)
    wide, repeat = (restored_branch(archive) for _ in ARMS)
    check_equal_state(wide, repeat)
    args = SimpleNamespace(device="cpu", loss=archive["config"]["loss"])
    rng = archive["torch_rng"]
    updates = []
    for step in range(2):
        losses, next_rng = {}, {}
        for arm, (model, position, optimizer) in zip(ARMS, (wide, repeat), strict=True):
            torch.set_rng_state(rng.clone())
            batch = batches[arm][step]
            losses[arm] = train_epoch(model, [batch], optimizer, args, position_bias=position)
            next_rng[arm] = torch.get_rng_state()
            counters = {int(state["step"].item()) for state in optimizer.state.values()}
            if len(optimizer.state) != 47 or counters != {49_475 + step}:
                raise ValueError("Every archived AdamW tensor must register exactly one successful update")
            values = [*model.parameters(), *position.parameters(),
                      *(value for state in optimizer.state.values() for value in state.values())]
            if any(not value.isfinite().all().item() for value in values):
                raise ValueError("Found nonfinite state after a continuation update")
        torch.testing.assert_close(next_rng["wide"], next_rng["repeat"], rtol=0, atol=0)
        rng = next_rng["wide"]
        if step == 0:
            if losses["wide"] != losses["repeat"]:
                raise ValueError("Shared batch losses differ")
            check_equal_state(wide, repeat)
        updates.append({"batch": "shared" if step == 0 else "distinct",
                        "candidate_rows_per_arm":int((~batch["candidate_padding"]).sum()),
                        "padded_history_length":batch["history_padding"].shape[1],
                        "positive_rows_per_arm":int(batch["target"].sum()), "loss_listnet":losses,
                        "adamw_counter_per_arm":49_475 + step})
    max_weight_delta = max(float((a.detach() - b.detach()).abs().max())
                           for a,b in zip(wide[0].parameters(), repeat[0].parameters(), strict=True))
    if max_weight_delta <= 0:
        raise ValueError("Different matched feeds must actually change the parameter trajectory")
    return {**report, "archive_sha256":digest(RESUME), "priors_sha256":digest(PRIORS), "precision":"CPU FP32",
            "priors_note":"Uses the local item-prior table in both arms; original per-shard prior map not required for this smoke.",
            "restored":"Model, position bias, AdamW groups and moments, CPU RNG",
            "archived_cuda_scaler_available":bool(archive["scaler"]), "shared_update_bitwise_equal":True,
            "optimizer_tensors_per_arm":47, "updates":updates, "max_model_weight_delta_after_distinct_batch":max_weight_delta}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    arguments = parser.parse_args()
    torch.set_num_threads(arguments.threads)
    torch.set_num_interop_threads(1)
    report = smoke()
    partial = arguments.output.with_suffix(".json.partial")
    partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    partial.replace(arguments.output)
