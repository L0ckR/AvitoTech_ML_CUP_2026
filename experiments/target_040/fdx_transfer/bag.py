"""Average the incumbent and both FDX transfers at fixed equal weights on the same score scale."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from neural_prepare import write_json
from ..fdx_pilot import blend
from ..full_graph import pool
from ..swing.measure import offsets
from . import swap


def run(run_dir, phase):
    source = run_dir / "swap"
    trees = run_dir / "tree"
    out = run_dir / "bag"
    out.mkdir(exist_ok=True)
    if phase == "test":
        graph_report = swap.checked_json(source / "test.json")
        tree_report = swap.checked_json(trees / "tree-oof.json")
        graph_file = swap.input_file(source / "test-raw.parquet", graph_report["raw_sha256"])
        tree_file = swap.input_file(trees / "tree-test-raw.parquet", tree_report["raw_test_sha256"])
        entry = graph_report["inputs"]["control_tree"]
        frame = pl.read_parquet(swap.input_file(Path(entry["file"]), entry["sha256"])).rename({"score": "control"}).sort(pool.KEYS)
        frame = pool.join_exact(frame, graph_file, "score", "graph")
    else:
        stem = "held" if phase == "temporal" else "oof"
        graph_report = swap.checked_json(source / f"{phase}.json")
        graph_file = swap.input_file(source / f"{stem}.parquet", graph_report["val_sha256"])
        tree_report = swap.checked_json(trees / f"tree-{phase}.json")
        tree_file = swap.input_file(trees / f"tree-{phase}-val.parquet", tree_report["val_sha256"])
        frame = pl.read_parquet(graph_file, columns=[*pool.KEYS, "control", "transfer"]).rename({"transfer": "graph"}).sort(pool.KEYS)
        original = pool.join_exact(frame.select(pool.KEYS), tree_file, "control", "matched")
        np.testing.assert_array_equal(frame["control"].to_numpy(), original["matched"].to_numpy())
    frame = pool.join_exact(frame, tree_file, "score", "tree")
    pred = frame.select(*pool.KEYS, "control", pl.mean_horizontal("control", "tree", "graph").cast(pl.Float32).alias("transfer"))
    if pred.null_count().to_numpy().any() or not pred["transfer"].is_finite().all():
        raise ValueError("Incomplete bag predictions")
    starts, sizes = offsets(pred["feed_id"].to_numpy())
    note = dict(weights=dict(control=1/3, graph=1/3, tree=1/3), graph_sha256=pool.digest(graph_file), tree_sha256=pool.digest(tree_file))
    if phase == "test":
        raw, sub = out / "test-raw.parquet", out / "submission.parquet"
        scored = pred.select(*pool.KEYS, pl.col("transfer").alias("score"))
        scored.write_parquet(raw)
        write_submission(scored, blend.TEMPLATE, sub)
        changes = blend.test_changes(pred["transfer"].to_numpy(), pred["control"].to_numpy(),
                                     np.repeat(np.arange(len(starts)),sizes), sizes, pred["item_id"].to_numpy())
        note.update(raw_sha256=pool.digest(raw), submission_sha256=pool.digest(sub), changes=changes,
                    inputs={"control_tree": entry}, test_rows=len(frame), test_feeds=len(starts))
    else:
        output = out / f"{stem}.parquet"
        pred.write_parquet(output)
        note.update(waves=swap.measure(pred, starts, phase), val_sha256=pool.digest(output))
    write_json(out / f"{phase}.json", note)
    print(phase, {k: v["ndcg"] for k, v in note.get("waves", {}).items()} or note["changes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="+", choices=("temporal", "oof", "test"))
    parser.add_argument("--run", type=Path, default=swap.RUN)
    args = parser.parse_args()
    for phase in args.phase:
        run(args.run, phase)
