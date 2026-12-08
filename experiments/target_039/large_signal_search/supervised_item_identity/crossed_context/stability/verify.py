"""Independently reconstruct temporal prior profiles from original train parquet."""
import json
import numpy as np

from .moment import CUT,HERE,WORK,SLATES,grab,historical,sample_parts,hashfile
from ..reference import independently_replay


def main():
    official=[p for s in ("val","test") for p in sorted((SLATES/s).glob("[0-9][0-9][0-9]"))]
    excluded=np.unique(np.concatenate([grab(p,"uid") for p in official]));excluded=excluded[excluded>0]
    current,ii,_,_=sample_parts(excluded);ids,lookup=np.unique(ii,return_inverse=True)
    mu,n,_=historical(ids,excluded)
    check=independently_replay(ids,n,mu.astype("f4"),excluded,before=CUT)
    sel=n[lookup]>0;amount=n[lookup[sel]].astype("f8")
    # Use an independent sum of outer products after redrawing from the fixed roster.
    zhat=(current[sel].astype("f8")-mu[lookup[sel]])*(amount/(5.+amount))[:,None]
    M=np.load(WORK/"source-moment.npy")
    out=np.zeros((40,40),"f8")
    order=np.random.default_rng(7821).permutation(len(zhat))
    for batch in np.array_split(order,37):
        x=zhat[batch]; out+=x.T@x
    err=float(abs(out/len(zhat)-M).max())
    assert err<1e-12
    check.update(max_second_moment_error=err,ref_end_exclusive=CUT,source_moment_sha256=hashfile(WORK/"source-moment.npy"))
    (HERE/"prior-replay.json").write_text(json.dumps(check,indent=2)+"\n")
    print(check,flush=True)

if __name__=="__main__":main()
