"""Compare a fixed 0.10 real or shuffled ID residual to the issued temporal fullFT200."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from .. import evaluate as ev, seed_pool
from ..weight_average import after_fullft


WEIGHT = .10
WORK = Path("/tmp/avito-retrieved-history-ranker/id-residual-pilot")
ARMS = ("real", "sham")


def inputs(frame, keys):
    needed = [*ev.KEY, *ARMS, "supported"]
    tab = frame.select(needed)
    if len(tab) != len(keys) or any(tab.null_count().row(0)):
        raise ValueError("A complete validation forecast with non-null keys, scores and support is required")
    if not all(tab.schema[k].is_integer() for k in ev.KEY) or tab.schema["supported"] != pl.Boolean:
        raise ValueError("Expected integer candidate keys and boolean support")
    if not all(tab.schema[k].is_numeric() for k in ARMS):
        raise ValueError("Real and sham residuals must be numeric")
    if not tab.select(ev.KEY).cast(keys.schema).equals(keys):
        tab = tab.sort(ev.KEY)
        if not tab.select(ev.KEY).cast(keys.schema).equals(keys):
            raise ValueError("Residual candidate keys differ from canonical validation keys")
    support = tab["supported"].to_numpy()
    columns = {arm:tab[arm].to_numpy().astype("f8",copy=False) for arm in ARMS}
    for arm, raw in columns.items():
        if not np.isfinite(raw).all() or np.any(raw[~support] != 0):
            raise ValueError(f"Non-finite {arm} residual or nonzero prediction outside its declared support")
        if np.max(np.abs(raw),initial=0.) > 3.000001:
            raise ValueError(f"{arm} residual exceeds the registered ±3 scale")
    return columns, support


def coverage_auc(y, supported, offsets, columns):
    """Tie-correct ROC AUC for supported positives versus supported negatives of the same feed."""
    wins = {name:0. for name in columns}
    macro = {name:0. for name in columns}
    feeds = pairs = n_ids = 0
    for left, right in zip(offsets[:-1],offsets[1:]):
        sl = slice(left,right)
        pos = supported[sl] & (y[sl] == 1)
        neg = supported[sl] & (y[sl] == 0)
        combinations = int(pos.sum()) * int(neg.sum())
        if combinations == 0:
            continue
        feeds += 1
        pairs += combinations
        n_ids += int(pos.sum())
        for name, values in columns.items():
            negatives = np.sort(values[sl][neg])
            positives = values[sl][pos]
            low = np.searchsorted(negatives,positives,"left")
            high = np.searchsorted(negatives,positives,"right")
            won = (low+high).sum() * .5
            wins[name] += won
            macro[name] += won / combinations
    return dict(feeds_with_pairs=feeds,distinct_supported_positive_rows_with_pairs=n_ids,
                observed_positive_negative_pairs=pairs,
                by_arm={k:{"mean_per_feed":float(macro[k]/feeds) if feeds else None,
                           "pooled_pairs":float(wins[k]/pairs) if pairs else None} for k in columns})


def paired(candidate, reference, y):
    result = ev.compare(candidate,reference,y)
    return {k:result[k] for k in ("delta","top1_helped","top1_hurt","top1_changed","feeds_helped","feeds_hurt")}


def wave(issued, z, columns, supported, f, i, y, offsets, target, judge):
    baseline = ev.assess(issued,f,i,y,judge)
    zero = ev.assess(z,f,i,y,judge)
    np.testing.assert_array_equal(baseline["rank"],zero["rank"])
    np.testing.assert_array_equal(baseline["ndcg"],zero["ndcg"])
    np.testing.assert_allclose(baseline["summary"]["ndcg"],target,atol=1e-12,rtol=0)
    measured = {name:ev.assess(z+WEIGHT*values,f,i,y,judge) for name,values in columns.items()}
    hit_count = int(y[supported].sum())
    support_counts = np.add.reduceat(supported.astype("i4"),offsets[:-1])
    cov = dict(candidates=int(supported.sum()), all_candidates=len(y),
               candidate_fraction=float(supported.mean()), positives=hit_count, all_positives=int(y.sum()),
               positive_fraction=float(hit_count/y.sum()) if y.sum() else None,
               feeds_with_support=int(np.count_nonzero(support_counts)),
               feeds_with_supported_positive=int(np.count_nonzero(np.add.reduceat(supported*y,offsets[:-1]))),
               nonzero_scores={name:int(np.count_nonzero(raw)) for name,raw in columns.items()})
    return dict(feeds=len(offsets)-1, issued_full_ndcg=baseline["summary"]["ndcg"], coverage=cov,
                zero_check=dict(ndcg=zero["summary"]["ndcg"],all_candidate_ranks_equal=True,
                                **paired(zero,baseline,y)),
                arms={k:dict(ndcg=v["summary"]["ndcg"],vs_issued=paired(v,baseline,y))
                      for k,v in measured.items()},
                real_vs_sham=paired(measured["real"],measured["sham"],y),
                supported_auc=coverage_auc(y,supported,offsets,columns))


def assess_frame(frame=None, validation_inputs_sha=None):
    keys, off = seed_pool.canonical("val")
    if frame is None:
        frame = keys.with_columns(pl.lit(0.).alias("real"),pl.lit(0.).alias("sham"),
                                  pl.lit(False).alias("supported"))
    columns, supported = inputs(frame,keys)
    with np.load(ev.DATA) as packed:
        d = dict(packed)
    kernel_receipt = json.loads((ev.kernel.HERE/"submission.json").read_text())
    parent = ev.parent_validation(d,kernel_receipt)
    base, external, rows, receipt = after_fullft.fullft_external(keys,d,parent)
    sizes = np.diff(off)[external]
    external_off = np.r_[0,sizes.cumsum()]
    frozen_z = ev.standardized(base,external_off)
    f, i, y = (d[k][rows] for k in ("f","i","y"))
    external_columns = {k:v[rows] for k,v in columns.items()}
    external_support = supported[rows]
    judge = ev.official_scorer()
    waves = {}
    for w in ("early","late"):
        feeds = d[w][external]
        candidate_mask = np.repeat(feeds,sizes)
        waves[w] = wave(base[candidate_mask],frozen_z[candidate_mask],
                        {k:v[candidate_mask] for k,v in external_columns.items()},
                        external_support[candidate_mask],f[candidate_mask],i[candidate_mask],y[candidate_mask],
                        np.r_[0,sizes[feeds].cumsum()],receipt["waves"][w]["candidate"],judge)
    return dict(reference_sha=after_fullft.ISSUED_FT, validation_data_sha=ev.DATA_SHA,
                validation_inputs_sha=validation_inputs_sha, reference_forecasts=receipt["inputs"],
                checked_validation_rows=len(keys), evaluated_external_rows=len(y),weight=WEIGHT,
                scoring="Within-feed float64 standardized fullFT200 + 0.10 * raw residual; pessimistic ties",
                waves=waves,
                improves_on_both_waves=all(v["arms"]["real"]["vs_issued"]["delta"] > 0 and
                                           v["real_vs_sham"]["delta"] > 0 for v in waves.values()))


def evaluate_file(path, validation_inputs_sha=None):
    path = Path(path)
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle,"sha256").hexdigest()
        handle.seek(0)
        table = pl.read_parquet(handle,columns=[*ev.KEY,*ARMS,"supported"])
    source = Path(__file__).with_name("fit.json")
    if path.resolve()==(WORK/"val.parquet").resolve():
        receipt=json.loads(source.read_text())
        if receipt["sha_prediction"]!=digest or receipt["protocol_sha"]!=ev.sha(source.with_name("protocol.md")):
            raise ValueError("Forecast or registered protocol differs from the fitting receipt")
        expected=ev.sha(source)
        if validation_inputs_sha is not None and validation_inputs_sha!=expected:
            raise ValueError("Different fitting receipt for the registered validation forecast")
        validation_inputs_sha=expected
    result = assess_frame(table,validation_inputs_sha)
    result.update(prediction_sha256=digest,predictions=str(path))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group=cli.add_mutually_exclusive_group()
    group.add_argument("--input",type=Path,default=WORK/"val.parquet")
    group.add_argument("--zero-check",action="store_true")
    cli.add_argument("--validation-inputs-sha")
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    result=assess_frame() if args.zero_check else evaluate_file(args.input,args.validation_inputs_sha)
    if args.output:
        ev.write_report(args.output,result)
    print(json.dumps(result,indent=2,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
