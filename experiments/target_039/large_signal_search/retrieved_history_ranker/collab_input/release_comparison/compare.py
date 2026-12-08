"""Compare pre-scored graph releases to the issued 666/80 file using their recorded weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from ... import evaluate as ev

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
BASE_MODEL = "666"
BASE_STEP = 80
BASE_FILE_SHA = "bfa07916940080a179eecd70969f22048d3b8f9ab61db4c98c36bdf895f1754e"


def tag(model, step, variant="source"):
    head = "graph-pool-42-666" if model == "equal-z" else f"cross-buyer-graph-muon{model}"
    return f"{head}-{step}-{variant}"


def load_release(model, step, keys, parent, parent_z, offsets, variant="source"):
    name = tag(model, step, variant)
    path = REPORTS / f"{name}-metrics.json"
    report = json.loads(path.read_text())
    if report["validation_sha256"] != ev.DATA_SHA or report["parent_sha256"] != ev.PARENT_SHA:
        raise ValueError(f"{name} uses a different validation roster or score parent")
    weight = report["selected_weight"]
    grid = report["calibration_grid"]
    if grid != list(ev.GRID) or weight != grid[np.argmax(report["calibration_full_ndcg"])]:
        raise ValueError(f"{name} weight disagrees with its published calibration curve")
    pred_path = Path(report["input_file"])
    pred_sha = ev.sha(pred_path)
    if pred_sha != report["input_sha256"] or report["rows_checked"] != len(keys):
        raise ValueError(f"{name} validation forecast differs from its receipt")
    if model == "equal-z":
        calibration = REPORTS / f"{name}-calibration.json"
        if ev.sha(calibration) != report["calibration_record_sha"]:
            raise ValueError(f"{name} pool calibration changed")
        receipt = json.loads(calibration.read_text())
        if (receipt["selected_weight"] != weight or receipt["provenance"] != report["pool_provenance"]
                or receipt["provenance"]["pooled_sha"] != pred_sha):
            raise ValueError(f"{name} pool differs from frozen forecast")
    elif report["graph_provenance"]["forecast_sha"] != pred_sha:
        raise ValueError(f"{name} forecast differs from graph inference receipt")
    if (model, step, variant) == (BASE_MODEL, BASE_STEP, "source"):
        submitted = report["release"]
        if ev.sha(Path(submitted["path"])) != BASE_FILE_SHA or submitted["sha256"] != BASE_FILE_SHA:
            raise ValueError("Issued 666/80 test submission changed")
        if report["graph_provenance"]["source_sha"] != submitted["test_graph_provenance"]["source_sha"]:
            raise ValueError("Different checkpoints were used for baseline validation and test")
    logits = ev.keyed_scores(pred_path, keys)
    ranked = ev.mixture(parent, logits, parent_z, ev.standardized(logits, offsets), weight)
    return ranked, report


def score_waves(scores, report, masks, data, judge):
    waves = {}
    for name, mask in masks.items():
        feed, item, target = (data[key][mask] for key in ("f", "i", "y"))
        values = scores[mask]
        stats = ev.assess(values, feed, item, target, judge)
        if report is not None:
            np.testing.assert_allclose(stats["summary"]["ndcg"], report["waves"][name]["selected_ndcg"],
                                       atol=1e-12, rtol=0)
        # Submission files contain only scores. For rank agreement, break score ties
        # deterministically by item_id without using the label.
        starts = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1]
        ends = np.r_[starts[1:], len(feed)]
        order = np.lexsort((item, -values, feed))
        rank = np.empty(len(target), dtype="i4")
        rank[order] = np.arange(len(target)) - np.repeat(starts, ends-starts) + 1
        ranked_feed, ranked_score = feed[order], values[order]
        stats.update(item_rank=rank, starts=starts, feed_sizes=ends-starts,
                     adjacent_ties=int(np.sum((ranked_feed[1:] == ranked_feed[:-1]) &
                                              (ranked_score[1:] == ranked_score[:-1]))))
        waves[name] = stats
    return waves


def compare(new, base, y):
    detail = ev.compare(new, base, y)
    delta = detail["delta"]
    np.testing.assert_allclose(delta, new["summary"]["ndcg"] - base["summary"]["ndcg"], atol=1e-12, rtol=0)
    feeds = len(base["ndcg"])
    top_changed = detail["top1_changed"]
    same = new["item_rank"] == base["item_rank"]
    matches_per_feed = np.add.reduceat(same.astype("i4"), new["starts"])
    return dict(feeds=feeds, candidates=len(y), base_ndcg=base["summary"]["ndcg"], ndcg=new["summary"]["ndcg"],
                delta=delta, top1_changed=top_changed, top1_same=feeds-top_changed,
                top1_helped=detail["top1_helped"], top1_hurt=detail["top1_hurt"],
                top1_changed_equal_relevance=top_changed-detail["top1_helped"]-detail["top1_hurt"],
                feeds_helped=detail["feeds_helped"], feeds_hurt=detail["feeds_hurt"],
                feeds_equal=feeds-detail["feeds_helped"]-detail["feeds_hurt"],
                rows_with_same_rank=int(same.sum()), row_rank_agreement=float(same.mean()),
                mean_within_feed_rank_agreement=float(np.mean(matches_per_feed/new["feed_sizes"])),
                feeds_with_identical_order=int(np.sum(matches_per_feed == new["feed_sizes"])),
                base_adjacent_score_ties=base["adjacent_ties"], adjacent_score_ties=new["adjacent_ties"])


def verify_issued(report):
    issued = report["release"]
    template = pl.read_parquet(ev.TEMPLATE)
    result = pl.read_parquet(issued["path"])
    if (ev.sha(ev.TEMPLATE) != issued["sample_sha256"] or result.schema != template.schema
            or not result.select(ev.KEY).equals(template.select(ev.KEY))):
        raise ValueError("Issued submission must exactly match sample rows and schema")
    keys = template.select(ev.KEY).sort(ev.KEY)
    feed = keys["feed_id"].to_numpy()
    off = np.r_[0, np.flatnonzero(feed[1:] != feed[:-1]) + 1, len(feed)]
    if len(keys) != issued["rows"] or len(off)-1 != issued["feeds"] or keys.is_duplicated().any():
        raise ValueError("Issued file refers to a different set of slates")
    parent_file = ev.kernel.HERE / report["parent_file"]
    raw_file = ev.PREDICTIONS / "cross-buyer-graph-muon666-80-test.parquet"
    if ev.sha(raw_file) != issued["model_sha256"] or ev.sha(parent_file) != ev.PARENT_SHA:
        raise ValueError("Base or model test scores changed")
    parent, raw = (ev.keyed_scores(file, keys) for file in (parent_file, raw_file))
    rebuilt = ev.mixture(parent, raw, ev.standardized(parent, off), ev.standardized(raw, off), report["selected_weight"])
    np.testing.assert_array_equal(rebuilt.view("u4"), result.sort(ev.KEY)["score"].to_numpy().view("u4"))
    check = dict(issued_sha256=BASE_FILE_SHA, forecast_sha256=issued["model_sha256"], parent_sha256=ev.PARENT_SHA,
                 weight=report["selected_weight"], test_rows=len(feed), test_feeds=len(off)-1,
                 scores_match_bitwise=True, same_keys_schema_and_order_as_sample=True)
    ev.write_report(HERE / "issued-file.json", check)


def main(args):
    if ev.sha(ev.DATA) != ev.DATA_SHA:
        raise ValueError("Official validation roster changed")
    with np.load(ev.DATA) as packed:
        data = dict(packed)
    ev.validate_groups(data)
    keys = pl.DataFrame(dict(feed_id=data["f"], item_id=data["i"]))
    offsets = data["off"]
    masks = {k: np.repeat(data[k], np.diff(offsets)) for k in ev.GROUPS}
    parent = ev.parent_validation(data, json.loads((ev.kernel.HERE/"submission.json").read_text()))
    parent_z = ev.standardized(parent, offsets)
    judge = ev.official_scorer()
    base_values, base_report = load_release(BASE_MODEL, BASE_STEP, keys, parent, parent_z, offsets)
    if args.verify_issued:
        verify_issued(base_report)
    base_stats = score_waves(base_values, base_report, masks, data, judge)
    for model in args.models:
        if (model, args.step, args.variant) == (BASE_MODEL, BASE_STEP, "source"):
            current, report = base_stats, base_report
        else:
            scores, report = load_release(model, args.step, keys, parent, parent_z, offsets, args.variant)
            current = score_waves(scores, report, masks, data, judge)
        label = tag(model, args.step, args.variant)
        payload = dict(
            baseline=tag(BASE_MODEL, BASE_STEP), baseline_test_sha256=BASE_FILE_SHA, baseline_public=None,
            baseline_val_sha256=base_report["input_sha256"], baseline_weight=base_report["selected_weight"],
            challenger=label, challenger_val_sha256=report["input_sha256"], challenger_weight=report["selected_weight"],
            data_sha256=ev.DATA_SHA, parent_sha256=ev.PARENT_SHA, weights_chosen_on="cal",
            waves={k:compare(current[k], base_stats[k], data["y"][m]) for k,m in masks.items()})
        dest = HERE/f"{label}.json"
        if dest.exists() and json.loads(dest.read_text()) != payload:
            raise ValueError(f"Comparison with the same name has changed: {label}")
        if not dest.exists():
            ev.write_report(dest, payload)
        print(label, {k:round(v["delta"], 7) for k,v in payload["waves"].items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, required=True, choices=(80,128,256,512))
    parser.add_argument("--models", nargs="+", choices=("42","666","equal-z"), default=("42","666","equal-z"))
    parser.add_argument("--variant", choices=("source","ft50"), default="source")
    parser.add_argument("--verify-issued", action="store_true", help="Reproduce all issued test scores bit for bit")
    main(parser.parse_args())
