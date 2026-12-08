"""Re-evaluate the second seed and an equal-weight expert under the frozen protocol."""
import json
from pathlib import Path
import polars as pl

from ..evaluate import HERE as EXP, KEYS, SOURCE, digest, run

HERE=Path(__file__).resolve().parent
WORK=Path("/tmp/avito-choice-expert")
ARM="add_personal_vs_intrinsic"


def main():
    sources={42:WORK/"validation-predictions.parquet",666:WORK/"validation-predictions-666.parquet"}
    tables={k:pl.read_parquet(v) for k,v in sources.items()}
    for seed,x in tables.items():
        assert x.select(KEYS).equals(tables[42].select(KEYS)) and len(x)==1389971
        assert all(x[n].is_finite().all() for n in SOURCE)
    scores=tables[42].select(KEYS).with_columns(
        ((tables[42][k].cast(pl.Float64)+tables[666][k].cast(pl.Float64))*.5).alias(k) for k in SOURCE)
    path=WORK/"validation-predictions-equal-42-666.parquet"
    scores.write_parquet(path,compression="zstd")
    runs={"42":EXP/"results.json","666":HERE/"seed-666.json","equal":HERE/"equal-42-666.json"}
    for task,file in (("666",sources[666]),("equal",path)):
        run(file,runs[task])
    data={k:json.loads(v.read_text()) for k,v in runs.items()}
    inputs={"42":sources[42],"666":sources[666],"equal":path}
    for name,r in data.items():
        assert r["input_sha256"]==digest(inputs[name]) and r["fit_feeds"]==7533
    assert len({r["evaluator_sha256"] for r in data.values()})==1
    assert len({r["protocol_sha256"] for r in data.values()})==1
    assert len({r["public_bins_sha256"] for r in data.values()})==1
    summary={"arm":ARM,"weight_of_each_expert":.5,"calibration_feeds":7533,
             "seed42_sha256":digest(sources[42]),"seed666_sha256":digest(sources[666]),"ensemble_sha256":digest(path),
             "models":{name:{w:d["waves"][w]["metrics"][ARM] for w in ("early","late","pooled")} for name,d in data.items()}}
    summary["release_supported"]=all(summary["models"][m][w][k]>0 for m in ("666","equal")
                                     for w in ("early","late") for k in ("delta_ndcg","delta_public_length_mix"))
    (HERE/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n")
    for m in summary["models"]:
        print(m,[round(summary["models"][m][w]["delta_ndcg"],7) for w in ("early","late","pooled")],flush=True)
    print("Release criterion",summary["release_supported"],flush=True)


if __name__=="__main__":
    main()
