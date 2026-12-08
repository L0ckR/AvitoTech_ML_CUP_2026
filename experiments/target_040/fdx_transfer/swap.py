"""Replace only the Graph192 adapter in the previous LambdaMART ensemble."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..fdx_pilot import blend
from ..full_graph import peers, pool
from ..swing.measure import ndcg, offsets
from ..warm_adaptation.run import within_feed

CACHE = blend.CACHE
RUN = CACHE / "fdx-transfer-dec02"
TREE = CACHE / "tree-mixture-544-graph-student64-target-mix"
MIXTURE = CACHE / "slate-mixture-544-graph-student64"
HISTORICAL = CACHE / "graph192-601/finetune-512-expanded"
GATE = Path(__file__).resolve().parents[1] / "full_graph/temporal-mixture-544-finetune-512-expanded-student512-1621-finetune-64-expanded.json"
KEYS = validation.KEYS


def checked_json(path):
    return json.loads(path.read_text())


def input_file(path, expected):
    if pool.digest(path) != expected:
        raise ValueError(f"Forecast fingerprint differs for {path}")
    return path


def sources(phase, run):
    direct = {}
    if phase == "temporal":
        gate = checked_json(GATE)
        tree_path = run / "tree/tree-temporal-val.parquet"
        tree_note = checked_json(run / "tree/tree-temporal.json")
        graph_path = run / "neural-held.parquet"
        graph_note = checked_json(run / "neural.json")
        companion = gate["companion"]
        old = input_file(HISTORICAL / "held.parquet", gate["temporal_held_sha"])
        student = input_file(Path(companion["root"]) / "held.parquet", companion["held_sha"])
        direct["control_tree"] = input_file(tree_path, tree_note["val_sha256"]), "control"
        direct["old_graph"] = old, "adapted"
        direct["student"] = student, "adapted"
        input_file(graph_path, graph_note["validation_sha256"])
        direct["new_graph"] = graph_path, "fdx_transfer"
        direct["cuda_graph"] = graph_path, "cuda_control"
        return direct
    split = "val" if phase == "oof" else "test"
    members = checked_json(MIXTURE / "report.json")["sources"]
    for name, tag in (("adapter", "old_graph"), ("adapter_2", "student")):
        ref = members[name]
        file, column, proof = peers.fold_member(Path(ref["root"]), ref["step"], split)
        if proof != ref:
            raise ValueError("Adapter identity differs from original ensemble")
        direct[tag] = file, column
    file, column, _ = peers.ensemble_member(TREE, split)
    direct["control_tree"] = file, column
    new = checked_json(run / "neural-folds.json")
    archived = checked_json(Path(members["adapter"]["root"]) / "report.json")
    for a, b in zip(new["folds"], archived["folds"], strict=True):
        if (a["held_sha"], a["train_sha"], a["seed"]) != (b["held_sha"], b["train_sha"], b["seed"]):
            raise ValueError("Adapter swap requires the same buyer folds and seeds")
    direct["new_graph"] = input_file(run / f"neural-folds-{split}.parquet", new[f"{split}_sha256"]), "score"
    return direct


def read_sources(direct):
    parent, column = direct["control_tree"]
    frame = pl.read_parquet(parent, columns=[*KEYS, column]).rename({column: "control"}).sort(KEYS)
    for name, (path, column) in direct.items():
        if name != "control_tree":
            frame = pool.join_exact(frame, path, column, name)
    if frame.null_count().to_numpy().any() or not all(frame.select(pl.exclude(KEYS).is_finite().all()).row(0)):
        raise ValueError("Missing or non-finite ensemble forecasts")
    return frame


def substitute(frame):
    starts, sizes = offsets(frame["feed_id"].to_numpy())
    off = np.r_[starts, frame.height]
    def norm(a):
        return within_feed(a, off)
    student = norm(frame["student"].to_numpy())
    def joint(col):
        return norm(.5 * (student + norm(frame[col].to_numpy())))
    original = joint("old_graph")
    control = frame["control"].to_numpy()
    cols = {"transfer": "new_graph"}
    if "cuda_graph" in frame.columns:
        cols["cuda_control"] = "cuda_graph"
    for name, column in cols.items():
        # Both constituents have coefficient 1/2 in the published tree ensemble.
        frame = frame.with_columns(pl.Series(name, (control + .5 * (joint(column) - original)).astype("f4")))
    return frame.select(*KEYS, "control", *cols), starts, sizes


def measure(frame, starts, phase):
    feed_ids = frame["feed_id"].to_numpy()
    meta = pl.read_parquet(blend.FLAT / "val/feeds.parquet", columns=["feed_id", "user_id", "timestamp"])
    meta = frame[starts].select("feed_id").join(meta, on="feed_id", how="left", validate="1:1", maintain_order="left")
    early = (meta["timestamp"].to_numpy() > validation.FIT_END) & (meta["timestamp"].to_numpy() <= validation.TUNE_END)
    late = meta["timestamp"].to_numpy() > validation.TUNE_END
    labels = validation.read_labels(CACHE / "raw/competition")
    if phase == "temporal":
        labels = labels.filter(pl.col("timestamp") > validation.FIT_END)
    y = validation.align(labels, frame.select(*KEYS, pl.col("control").alias("score")))["target"].to_numpy()
    waves = dict(early=early, late=late, held=early | late)
    if phase == "oof":
        waves["all"] = np.ones(len(starts), bool)
    metrics = {k: ndcg(feed_ids, y, frame[k].to_numpy()) for k in frame.columns if k not in KEYS}
    users = meta["user_id"].to_numpy()
    reports = {}
    for name, mask in waves.items():
        reports[name] = dict(feeds=int(mask.sum()), ndcg={k: float(v[mask].mean()) for k, v in metrics.items()},
                             paired={k: pool.pair(v[mask], metrics["control"][mask], users[mask], feed_ids[starts][mask])
                                     for k, v in metrics.items() if k != "control"})
        if "cuda_control" in metrics:
            reports[name]["transfer_vs_cuda"] = pool.pair(metrics["transfer"][mask], metrics["cuda_control"][mask],
                                                         users[mask], feed_ids[starts][mask])
    if (early.sum(), late.sum()) != (2069, 4811):
        raise ValueError("Unexpected validation waves")
    return reports


def run_phase(phase, run, out):
    paths = sources(phase, run)
    data, starts, sizes = substitute(read_sources(paths))
    note = dict(inputs={k: dict(file=str(p), column=c, sha256=pool.digest(p)) for k, (p, c) in paths.items()})
    if phase == "test":
        dest = out / "submission.parquet"
        raw = out / "test-raw.parquet"
        pred = data.select(*KEYS, pl.col("transfer").alias("score"))
        pred.write_parquet(raw)
        write_submission(pred, blend.TEMPLATE, dest)
        changes = blend.test_changes(data["transfer"].to_numpy(), data["control"].to_numpy(),
                                     np.repeat(np.arange(len(starts)),sizes), sizes, data["item_id"].to_numpy())
        note.update(test_rows=data.height, test_feeds=len(starts), changes=changes, raw_sha256=pool.digest(raw),
                    submission_sha256=pool.digest(dest))
    else:
        dest = out / ("held.parquet" if phase == "temporal" else "oof.parquet")
        data.write_parquet(dest)
        note.update(waves=measure(data, starts, phase), val_sha256=pool.digest(dest))
    write_json(out / f"{phase}.json", note)
    print(phase, {k: v["ndcg"] for k, v in note.get("waves", {}).items()} or note["changes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="+", choices=("temporal", "oof", "test"))
    parser.add_argument("--run", type=Path, default=RUN)
    args = parser.parse_args()
    output = args.run / "swap"
    output.mkdir(parents=True, exist_ok=True)
    for phase in args.phase:
        run_phase(phase, args.run, output)
