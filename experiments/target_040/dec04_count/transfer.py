"""Test whether the learned marginal count correction also transfers to frozen strong ensembles."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from ..dec04_shift.rank import ENSEMBLES,paired
from ..dec04_stack import scores
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify
from .data import FAMILIES, OUT

CORRECTIONS = {"chosen":("mixture","single"),"conditional":("fixed_gated","single"),
               "varying_gate":("fixed_gated","constant_experts")}
WEIGHTS=(0.,.35,.7,1.,1.5)


def corrections(family,split):
    folder=OUT/family
    arrays={s:np.load(folder/f"{s}-{split}.npy") for s in ("single","mixture","fixed_gated","constant_experts")}
    return {nm:arrays[a]-arrays[b] for nm,(a,b) in CORRECTIONS.items()}


def run():
    t,r,keys=blend.load_split(blend.FLAT,"val",scores.ALIGN["val"])
    labels=verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),t,r,keys)
    y=labels["target"].to_numpy()
    n=t["M"].to_numpy();masks=blend.wave_masks(t)
    e=masks["early"];er=e[r];et=t.filter(e);one=np.ones(e.sum(),bool)
    tt,_,test_keys=blend.load_split(blend.FLAT,"test",scores.ALIGN["test"]);nt=tt["M"].to_numpy()
    report={}
    for name,folder in ENSEMBLES.items():
        dest=OUT/"transfer"/name;dest.mkdir(exist_ok=True,parents=True)
        allowed=("strict",) if name=="strict" else tuple(FAMILIES)
        base=normalize(np.load(folder/"oof-val.npy"),n)
        forward=normalize(np.load(folder/"temporal-val.npy"),n)
        test=normalize(np.load(folder/"test.npy"),nt)
        grid={}
        for f in allowed:
            data=corrections(f,"temporal-val")
            for c,delta in data.items():
                for w in WEIGHTS:
                    v=forward[er]+w*delta[er]
                    grid[f,c,w]=float(scores.pack(v,y[er],et,one).mean())
        f,c,w=max(grid,key=grid.get)
        oof=base+w*corrections(f,"oof-val")[c]
        fw=forward+w*corrections(f,"temporal-val")[c]
        out=test+w*corrections(f,"test")[c]
        np.save(dest/"oof-val.npy",oof);np.save(dest/"temporal-val.npy",fw);np.save(dest/"test.npy",out)
        future={j:masks[j] for j in ("early","late","held")}
        forward_comparison=paired(fw,forward,y,t,masks)
        report[name]=dict(choice=[f,c,w],grid={str(k):v for k,v in grid.items()},oof=scores.official_report(labels,oof,t,r,masks)[0],
                       forward=scores.official_report(labels,fw,t,r,future)[0],vs_base_oof=paired(oof,base,y,t,masks),
                       vs_base_forward={j:forward_comparison[j] for j in future},
                       test=blend.serialize_submission(dest/"submission.parquet",out,test_keys,blend.TEMPLATE))
        print("transfer",name,report[name]["choice"],report[name]["oof"],report[name]["forward"],flush=True)
    for p in (OUT/"transfer/results.json",Path(__file__).parent/"transfer.json"):p.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":run()
