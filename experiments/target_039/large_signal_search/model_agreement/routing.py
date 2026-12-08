"""Non-deployable upper bound from choosing the best whole-slate output using its labels."""
import json
from pathlib import Path
import numpy as np
import polars as pl

from .library import ROOT, HERE, WORK, DATA
from .measure import outcomes

G=ROOT/"experiments/target_039/position_permutation/refit/gate120/per_feed.parquet"
D=Path("/tmp/avito-fulltrain/target-039-results/depth-039/comparison/per_feed.parquet")


def main():
    from ..organic_choices.evaluate import baselines
    data=np.load(DATA)
    full=pl.read_parquet(WORK/"val.parquet")
    raw,_,_,choice,_=baselines()
    keys=["feed_id","item_id"]
    assert raw.select(keys).cast(full.select(keys).schema).equals(full.select(keys))
    held=data["early"]|data["late"]
    feeds=data["f"][data["off"][:-1]]
    gates=pl.read_parquet(G).sort("feed_id")
    depth=pl.read_parquet(D).sort("feed_id")
    for t in (depth,gates):np.testing.assert_array_equal(t["feed_id"],feeds[held])
    sid_prefix=pl.read_parquet(ROOT/"solution/sid-prefix-pilot-20261118/per_feed.parquet").sort("feed_id")
    np.testing.assert_array_equal(sid_prefix["feed_id"],feeds[held])
    held_rows=np.repeat(held,np.diff(data["off"]))
    f,i,y=(data[k][held_rows] for k in ("f","i","y"))
    offset=np.r_[0,np.flatnonzero(np.diff(f))+1,len(f)]
    def nd(x):return outcomes(x,y,f,i,offset)[2]
    per={c:nd(full[c].to_numpy()[held_rows]) for c in full.columns if c not in keys}
    per["choice_release"]=nd(choice["choice_release"][held_rows])
    per["sid_prefix"]=sid_prefix["deployment_semantic_ndcg"].to_numpy()
    per["sid_51_119"]=gates["predecessor"].to_numpy()
    per["depth_120"]=np.where(gates["size"]>=120,depth["ensemble_depth2"],per["sid_51_119"])
    per["refit"]=gates["temporal_incumbent"].to_numpy()
    per["selected"]=gates["temporal_gate"].to_numpy()
    np.testing.assert_allclose(per["r02"],gates["r02"],atol=1e-13,rtol=0)
    np.testing.assert_allclose(per["sid_release"],gates["sid_branch"],atol=1e-13,rtol=0)
    assert np.isfinite(np.stack(list(per.values()))).all()
    released=["public","r02","sid_prefix","sid_release","sid_51_119","depth_120","refit","selected","choice_release"]
    families=["public","r02","sid_release","r02_source","catboost","hstu"]
    if "sid_warm" in per:families.append("sid_warm")
    sets={"nine_releases":released,"six_frozen_rankers":families,"releases_and_rankers":list(dict.fromkeys(released+families)),
          "all_including_standalone_choice_and_graph":list(per)}
    final=(HERE/"results.json").is_file()
    results=json.loads((HERE/"results.json" if final else WORK/"partial.json").read_text())
    rule=results["frozen"]
    report={"pool":sets,"selected_rule":rule,"waves":{}}
    gap=.39-.3727161009
    for w in ("early","late"):
        s=data[w][held]
        base=per["public"][s]
        row={"feeds":int(s.sum()),"public":float(base.mean()),"mean_standalone":{k:float(v[s].mean()) for k,v in per.items()}}
        for pool,models in sets.items():
            oracle=np.max(np.stack([per[k][s] for k in models]),axis=0)
            d=oracle-base
            rule_delta=results["waves"][w]["groups"][rule]["real"]["delta"] if rule else 0.0
            row[pool]={"oracle_ndcg":float(oracle.mean()),"delta":float(d.mean()),"feeds_improved":int((d>1e-12).sum()),
                       "gap_as_share_of_oracle":float(gap/d.mean()),"selected_rule_share":float(rule_delta/d.mean())}
        report["waves"][w]=row
    dest=HERE/"routing.json" if final else WORK/"partial-routing.json"
    dest.write_text(json.dumps(report,indent=2)+"\n")
    for w,row in report["waves"].items():print(w,[(k,round(row[k]["delta"],6)) for k in sets],flush=True)


if __name__=="__main__":main()
