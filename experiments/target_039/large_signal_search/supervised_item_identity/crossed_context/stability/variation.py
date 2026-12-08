"""Within-feed spread of three randomly offered candidates per sampled source buyer."""
import json
import numpy as np

from .moment import HERE, SLATES, grab, sample_parts


def main():
    official=[p for split in ("val","test") for p in (SLATES/split).glob("[0-9][0-9][0-9]")]
    excluded=np.unique(np.concatenate([grab(p,"uid") for p in official]));excluded=excluded[excluded>0]
    raw,_,_,_=sample_parts(excluded)
    data=raw[:,:5].reshape(-1,3,5).astype("f8")
    span=np.ptp(data,axis=1)
    centered=data-data.mean(axis=1,keepdims=True)
    out=dict(feeds=len(data),distinct_epsilon=1e-6,
             fraction_nonconstant_by_column=(span>1e-6).mean(0).tolist(),
             mean_three_candidate_range=span.mean(0).tolist(),
             global_sd=data.reshape(-1,5).std(0).tolist(),
             within_triple_rms=np.sqrt(np.mean(centered**2,axis=(0,1))).tolist())
    (HERE/"variation.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
