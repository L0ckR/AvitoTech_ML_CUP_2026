"""Prior exposure support on each chronological roster, without targets."""
import json
import numpy as np
from .reference import WORK, HERE, SLATES, grab, locate, mapping


def main():
    ids=grab(WORK,"ref-ids");counts=grab(WORK,"ref-n"); index=mapping(ids,"i4")
    cuts=(1,2,5,10,100)
    summary={}
    for split in ("val","test"):
        groups={}
        for k in range(64):
            p=SLATES/split/f"{k:03d}"
            size=grab(p,"size");t=grab(p,"timestamp");ii=grab(p,"iid");ix=locate(index,ii)
            assert np.all(ix>=0)
            base=counts[ix];groups_in=({"early":(t>1790110848)&(t<=1790233728),"late":t>1790233728}
                        if split=="val" else {"presumed_public":t<=1790497920,"full_test":np.ones(len(t),bool)})
            for tag,feeds in groups_in.items():
                entry=groups.setdefault(tag,dict(feeds=0,candidates=0,support={str(j):0 for j in cuts}))
                degree=base[np.repeat(feeds,size)]
                entry["feeds"]+=int(feeds.sum());entry["candidates"]+=len(degree)
                for cut in cuts:entry["support"][str(cut)]+=int((degree>=cut).sum())
        summary.update(groups)
    (HERE/"reference-coverage.json").write_text(json.dumps(summary,indent=2)+"\n")
    print({k: (v["candidates"],{cut:round(count/v["candidates"],4) for cut,count in v["support"].items()})
            for k,v in summary.items()})
if __name__=="__main__":main()
