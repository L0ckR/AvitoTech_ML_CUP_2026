"""Calibrate source-only ranker scores on earlier randomized feeds and compare later full NDCG."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..aligned_history.compare import bootstrap
from ..swing.measure import fit, ndcg, offsets
from ..warm_adaptation.run import within_feed

KEYS = ["feed_id", "item_id"]
DEFAULT_R02 = Path(".cache/target040/warm_adaptation/candidate-validation.parquet")
PAIRED_ARMS = {"trajectory": ("permuted", "next_open"), "policy": ("ordered", "exploration"),
               "debias": ("ordinary", "shuffled_position", "unbiased"),
               "neighbours": ("distant_history","near_history"), "causal": ("start_query","fe")}


def paired_sources(args):
    for label, arms in PAIRED_ARMS.items():
        path = getattr(args,label,None)
        if path:
            yield label,arms,path


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def join_exact(frame, source, column, name):
    added = pl.read_parquet(source, columns=[*KEYS,column]).rename({column:name})
    if added.height != frame.height:
        raise ValueError(f"Row count differs for {name}")
    frame = frame.join(added, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if frame[name].null_count() or not frame[name].is_finite().all():
        raise ValueError(f"Unmatched keys or nonfinite {name} entries")
    return frame


def verify_r02_test(path, validation_sha):
    parity = json.loads(Path(__file__).with_name("r02-parity.json").read_text())
    certified = parity["cpu_receipts"]
    if validation_sha not in (certified["val"]["score_sha256"], parity["gpu_val_sha"]):
        raise ValueError("Unknown validation weights for this r02 calibration")
    if digest(path) != certified["test"]["score_sha256"]:
        raise ValueError("Test r02 predictions differ from the paired checkpoint receipt")


def verify_model_pair(validation_path, test_path, expected_validation_sha):
    val, test = [json.loads(p.with_suffix(".json").read_text()) for p in (validation_path,test_path)]
    if (validation_path == test_path or digest(validation_path) != expected_validation_sha
            or val["prediction_sha256"] != expected_validation_sha
            or val["model_sha256"] != test["model_sha256"] or test["prediction_sha256"] != digest(test_path)):
        raise ValueError(f"Test predictions differ from fitted weights for {test_path}")


def design(args, split):
    paths = sorted((args.raw/split/"impressions").glob("part-*.parquet"))
    if len(paths) != 64:
        raise ValueError(f"Incomplete split {split}")
    columns = ["item_id","target"] if split == "val" else ["item_id"]
    frame = pl.read_parquet(paths, columns=["feed_id","timestamp","user_id",*columns]).explode(columns).sort(KEYS)
    if frame.height != {"val":1389971,"test":2904806}[split]:
        raise ValueError("Filtered or incomplete slates")
    frame = join_exact(frame, args.r02, args.r02_column, "r02")
    feature = {"r02": frame["r02"].to_numpy()}
    feed = frame["feed_id"].to_numpy()
    start, sizes = offsets(feed)
    core = ["r02"]
    if args.graph:
        frame = join_exact(frame, args.graph, "score", "graph")
        feature["graph"] = within_feed(frame["graph"].to_numpy(), np.r_[start,len(feed)])
        core.append("graph")
    variants = {"source": core}
    for label,arms,path in paired_sources(args):
        for arm in arms:
            name = label + "_" + arm
            frame = join_exact(frame, path, arm, name)
            feature[name] = within_feed(frame[name].to_numpy(), np.r_[start,len(feed)])
            variants[arm] = [*core, name]
    if args.items:
        frame = frame.join(pl.read_parquet(args.items), on="item_id", how="left", validate="m:1", maintain_order="left")
        if frame["shown"].null_count():
            raise ValueError("Missing lookup for an evaluation item")
        hits = frame["hits"].to_numpy()
        feature["frequency"] = np.log1p(frame["shown"].to_numpy()).astype("f4")
        for name in ("position","context"):
            expected = frame["expected_"+name].to_numpy()
            feature[name] = (np.log1p(hits.astype("f8")) - np.log1p(expected)).astype("f4")
        variants.update(frequency=[*core,"frequency"], position=[*core,"frequency","position"],
                        context=[*core,"frequency","context"])
    return frame, feature, variants, start


def pair(a, b, users, feed_ids):
    difference = a-b
    return dict(delta=float(difference.mean()), ci95=bootstrap(difference,users,feed_ids,224061),
                better=int((difference>1e-12).sum()), worse=int((difference < -1e-12).sum()))


def calibrate(args):
    frame, x, variants, starts = design(args, "val")
    feed, user, ts, y = (frame[k].to_numpy() for k in ("feed_id","user_id","timestamp","target"))
    later = ts > validation.FIT_END
    fit_mask = ~later & ~np.isin(user, np.unique(user[later & (user>0)]))
    if fit_mask[starts].sum() != 7533:
        raise ValueError("Unexpected fit roster")
    reference = pl.DataFrame({"feed_id":feed[starts]}).join(
        pl.read_parquet(validation.ARCHIVE,columns=["feed_id","issued_swa512"]), on="feed_id",
        how="left", validate="1:1", maintain_order="left")
    metric = {"issued_swa512":reference["issued_swa512"].to_numpy(), "r02":ndcg(feed,y,x["r02"])}
    if "graph" in x:
        metric["graph"] = ndcg(feed,y,x["graph"])
    for label,arms,_ in paired_sources(args):
        for arm in arms:
            metric[arm + "_alone"] = ndcg(feed, y, x[label + "_" + arm])
    fitted = {}
    for arm, names in variants.items():
        matrix = np.column_stack([x[n] for n in names])
        scores, weights = fit(matrix, y, feed, fit_mask)
        metric[arm] = ndcg(feed, y, scores)
        fitted[arm] = dict(inputs=names, coefficients=weights)
    comparisons = [("source","r02")] + ([("source","graph")] if "graph" in x else [])
    if args.items:
        comparisons.extend([("frequency","source"), ("position","frequency"), ("context","position"),
                            ("context","source")])
    for _,arms,_ in paired_sources(args):
        comparisons.extend((arms[-1],control) for control in arms[:-1])
        comparisons.extend((arm,"source") for arm in arms)
    comparisons.extend((arm,"issued_swa512") for arm in variants)
    waves = {}
    for wave, mask in (("early",later & (ts<=validation.TUNE_END)), ("late",ts>validation.TUNE_END)):
        live = mask[starts]
        if (int(live.sum()),int(mask.sum())) != validation.EXPECTED[wave]:
            raise ValueError(f"Unexpected {wave} group")
        values = {k:v[live] for k,v in metric.items()}
        if not all(np.isfinite(v).all() for v in values.values()):
            raise ValueError(f"Incomplete reference on {wave}")
        waves[wave] = dict(feeds=int(live.sum()), rows=int(mask.sum()),
                           ndcg={k:float(v.mean()) for k,v in values.items()},
                           paired={a+"_minus_"+b:pair(values[a],values[b],user[starts][live],feed[starts][live])
                                   for a,b in comparisons})
    result = dict(fit_feeds=int(fit_mask[starts].sum()), fit_rows=int(fit_mask.sum()), models=fitted,
                  waves=waves, r02_validation_sha256=digest(args.r02), graph_validation_sha256=digest(args.graph) if args.graph else None,
                  item_table_sha256=digest(args.items) if args.items else None)
    for label,_,path in paired_sources(args):
        result[label + "_validation_sha256"] = digest(path)
    write_json(args.output, result)
    print({name:wave["ndcg"] for name,wave in waves.items()}, flush=True)


def predict(args):
    recipe = json.loads(args.recipe.read_text())
    params = recipe["models"][args.variant]
    verify_r02_test(args.r02, recipe["r02_validation_sha256"])
    if ("graph" in params["inputs"]) != bool(args.graph):
        raise ValueError("Test graph must match fitted model inputs")
    if recipe["item_table_sha256"] != (digest(args.items) if args.items else None):
        raise ValueError("Item table differs from calibration")
    frame, x, variants, _ = design(args, "test")
    if variants[args.variant] != params["inputs"]:
        raise ValueError("Model input order differs from calibration")
    if args.graph:
        name = "val.parquet" if args.graph.name=="test.parquet" else args.graph.name.replace("-test.parquet","-val.parquet")
        validation_path = args.graph.with_name(name)
        verify_model_pair(validation_path, args.graph, recipe["graph_validation_sha256"])
    for label,arms,path in paired_sources(args):
        if args.variant in arms:
            verify_model_pair(path.with_name("val.parquet"), path, recipe[label + "_validation_sha256"])
    matrix = np.column_stack([x[n] for n in params["inputs"]])
    score = (matrix @ np.asarray(params["coefficients"])).astype("f4")
    tmp = args.output.with_suffix(".partial")
    write_submission(frame.select(KEYS).with_columns(pl.Series("score",score)),
                     args.raw/"sample_submission.parquet", tmp)
    tmp.replace(args.output)
    print(len(score), digest(args.output), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("fit","test"))
    p.add_argument("--raw",type=Path,default=Path(".cache/target040/raw/competition"))
    p.add_argument("--r02",type=Path)
    p.add_argument("--r02-column")
    p.add_argument("--graph",type=Path)
    p.add_argument("--trajectory",type=Path)
    p.add_argument("--policy",type=Path)
    p.add_argument("--debias",type=Path)
    p.add_argument("--neighbours",type=Path)
    p.add_argument("--causal",type=Path)
    p.add_argument("--items",type=Path)
    p.add_argument("--recipe",type=Path)
    variants = ["source","frequency","position","context",*(arm for arms in PAIRED_ARMS.values() for arm in arms)]
    p.add_argument("--variant",choices=variants,default="source")
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.r02 is None:
        a.r02 = DEFAULT_R02 if a.action=="fit" else Path(".cache/target040/graph-pool/r02-test.parquet")
    if not a.r02_column:
        a.r02_column = "pretrained" if a.r02 == DEFAULT_R02 else "score"
    if a.action=="test" and not a.recipe:
        p.error("An earlier fitted recipe is required to score test")
    for label, arms in PAIRED_ARMS.items():
        if a.variant in arms and getattr(a,label) is None:
            p.error(f"The {a.variant} variant requires --{label}")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    (calibrate if a.action=="fit" else predict)(a)
