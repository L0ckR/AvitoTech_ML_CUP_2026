"""Package the order-invariant target readout using its already fitted coefficients."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from evaluate import write_submission
from .fit import HERE, ROOT, WORK, archive, axes
from ...crossed_context.evaluate import INCUMBENT, PUBLIC_DIR, TEMPLATE
from ....target_guided_updates.evaluate import components, digest

KEYS=["feed_id","item_id"]
OUT=HERE/"submission-history-competitive-share.parquet"


def main():
    validation=json.loads((HERE/"target.json").read_text())
    candidate=validation["results"]["bag"]
    assert all(candidate[w]["delta"]>0 for w in ("calibration","early","late"))
    incumbent=json.loads((PUBLIC_DIR/"public-result.json").read_text())
    assert incumbent["local_sha256"]==digest(INCUMBENT)
    raw=pl.read_parquet(INCUMBENT).sort(KEYS)
    f,i=raw["feed_id"].to_numpy(),raw["item_id"].to_numpy()
    assert np.array_equal(f,archive("test","feed")) and np.array_equal(i,archive("test","item"))
    b=raw["score"].to_numpy()
    x=axes(np.load(WORK/"test.npy",mmap_mode="r"),"bag")
    pred=(b.astype("f8")+x@validation["weights"]["bag"]).astype("f4")
    assert np.isfinite(pred).all()
    st,sz=components(f)
    r0=np.lexsort((i,-b,f))
    r1=np.lexsort((i,-pred,f))
    t0=np.repeat(st,sz)
    top10=np.arange(len(f))-t0<10
    before=np.zeros(len(f),bool); after=before.copy()
    before[r0[top10]]=True; after[r1[top10]]=True
    assert len(st)==28595 and len(f)==2904806
    with TemporaryDirectory(dir=HERE) as fold:
        tmp=Path(fold)/"submission.parquet"
        write_submission(raw.select(KEYS).with_columns(pl.Series("score",pred)),TEMPLATE,tmp)
        back=pl.read_parquet(tmp); template=pl.read_parquet(TEMPLATE)
        assert back.select(KEYS).equals(template.select(KEYS)) and back.schema==template.schema
        assert np.array_equal(back.sort(KEYS)["score"],pred)
        tmp.replace(OUT)
    receipt=dict(file=OUT.name,sha256=digest(OUT),base_public=incumbent["public_ndcg"],base_sha256=digest(INCUMBENT),
                 input_manifest=digest(ROOT/"test"/"dataset.json"),validation_report=digest(HERE/"target.json"),
                 coefficients=validation["weights"]["bag"],feeds=len(st),rows=len(f),template_sha256=digest(TEMPLATE),
                 changed_first=int((r0[st]!=r1[st]).sum()),changed_top10_feeds=int(np.add.reduceat((before!=after).astype("i4"),st).astype(bool).sum()),
                 submitted=False)
    (HERE/"submission.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt,flush=True)


if __name__=="__main__":main()
