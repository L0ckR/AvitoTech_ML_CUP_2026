"""Apply the already fitted order-calibration function to the deployed graph r02 on 120+ feeds."""
import json
import tempfile
from pathlib import Path
import numpy as np
import polars as pl
from evaluate import write_submission
from ...sequential_transducer.context_readout.fit import make_baseline
from ...target_guided_updates.evaluate import FIT_END,TUNE_END,assess,compare,components,digest,official_scorer
from ...order_conditioned_ranker.release import gate,WORK as ORDER_CACHE,HERE as ORDER
from ...graph_tokens_full.evaluate import map_to_archive,WORK as GRAPH_CACHE,HERE as GRAPH
from ....learner.fit import R02,TEMPLATE
from ...exact_covisits.recent.release import HERE as PUBLIC

HERE=Path(__file__).resolve().parent
KEYS=["feed_id","item_id"]
FILE="submission-covisits-graph-and-order-120plus.parquet"


def card(folder,file="submission.json"):
    return json.loads((folder/file).read_text())


def composed(base,graph,order,long,slope):
    score=base.copy()
    score[long]=(order[long].astype("f8")+slope*(graph[long].astype("f8")-base[long])).astype("f4")
    assert np.isfinite(score).all()
    return score


def test_order(parent, joint):
    sort_columns = ["feed_id", "score", "item_id"]
    descending = [False, True, False]
    before = parent.sort(sort_columns, descending=descending)
    after = joint.sort(sort_columns, descending=descending)
    feeds = before["feed_id"].to_numpy()
    np.testing.assert_array_equal(feeds, after["feed_id"].to_numpy())
    start, size = components(feeds)
    changed = before["item_id"].to_numpy() != after["item_id"].to_numpy()
    changed_feed = np.logical_or.reduceat(changed, start)

    def top_ties(frame):
        scores = frame["score"].to_numpy()
        first = start[size > 1]
        return int(np.sum(scores[first] == scores[first + 1]))

    return dict(tie_break="item_id ascending after score descending", feeds=len(start),
                total_changed=int(changed_feed.sum()), first_changed=int(changed[start].sum()),
                changed_short_feeds=int(changed_feed[size < 120].sum()),
                parent_top_ties=top_ties(before), joint_top_ties=top_ties(after))


def validate():
    data,b,_,_=make_baseline()
    f,i,y,t=[data[k] for k in ("f","i","y","t")]
    st,n=components(f)
    long=np.repeat(n>=120,n)
    parent=card(PUBLIC)
    graph_card=card(GRAPH,"long-submission.json")
    order_card=card(ORDER)
    assert parent["sha256"]==order_card["parent_sha256"]==graph_card["parent_sha256"]
    k=pl.read_parquet(ORDER_CACHE/"val-keys.parquet")
    np.testing.assert_array_equal(k["feed_id"],f);np.testing.assert_array_equal(k["item_id"],i)
    v=np.load(ORDER_CACHE/"val-scores.npz")
    weights=order_card["weights"]
    order=gate(b,v["real_random"]-v["real_logged"],st,n,weights)
    held=t>FIT_END
    ff,ii,base=f[held],i[held],b[held]
    graph=base.astype("f8")
    for seed in (42,666):
        src=pl.read_parquet(R02/f"seed-{seed}/validation_predictions.parquet").sort(KEYS)
        np.testing.assert_array_equal(src["feed_id"],ff);np.testing.assert_array_equal(src["item_id"],ii)
        archive=src["score"].to_numpy()
        alt=np.load(GRAPH_CACHE/f"gain-pred-{seed}-real.npy",mmap_mode="r")[held]
        graph+=(map_to_archive(alt,archive,ff,ii).astype("f8")-archive)/3.
    graph=np.where(long[held],graph.astype("f4"),base)
    order=order[held]
    joined=composed(base,graph,order,long[held],weights["base"])
    judge=official_scorer()
    result={}
    for w,m in (("early",t[held]<=TUNE_END),("late",t[held]>TUNE_END)):
        yy=y[held][m]
        vals={k:assess(a[m],ff[m],ii[m],yy,judge) for k,a in (("base",base),("graph",graph),("order",order),("joint",joined))}
        nfeed=len(vals["base"]["ndcg"])
        comparisons={k:compare(vals["joint"],r,yy) for k,r in vals.items() if k!="joint"}
        dg=compare(vals["graph"],vals["base"],yy)["delta"]
        do=compare(vals["order"],vals["base"],yy)["delta"]
        np.testing.assert_allclose(dg,graph_card[w]["all_feed_delta"],atol=1e-12,rtol=0)
        np.testing.assert_allclose(do,order_card["validation_replay"][w]["delta_all"],atol=1e-12,rtol=0)
        p=vals["joint"]["ndcg"]-vals["base"]["ndcg"]
        longs=np.diff(np.r_[np.flatnonzero(np.r_[True,ff[m][1:]!=ff[m][:-1]]),len(yy)])>=120
        assert np.all(p[~longs]==0)
        result[w]=dict(feeds=nfeed,long_feeds=int(longs.sum()),joint=float(vals["joint"]["summary"]["ndcg"]),
                       difference_on_long=float(p[longs].mean()),standalone_graph=dg,standalone_order=do,compared_with=comparisons)
    accepted=all(w["compared_with"]["base"]["delta"]>0 for w in result.values()) and all(
        sum(w["feeds"]*w["compared_with"][name]["delta"] for w in result.values())>0 for name in ("order","graph"))
    report=dict(waves=result,accepted=bool(accepted),order_scale=weights["base"],parent_sha=parent["sha256"],
                graph_sha=graph_card["sha256"],order_sha=order_card["sha256"],weights_selected_in_this_experiment=False,
                external_waves_previously_used_in_parent_selection=True)
    (HERE/"validation.json").write_text(json.dumps(report,indent=2)+"\n")
    return report


def release(report):
    old,graph_card,order_card=card(PUBLIC),card(GRAPH,"long-submission.json"),card(ORDER)
    frames=[]
    for directory,receipt in ((PUBLIC,old),(GRAPH,graph_card),(ORDER,order_card)):
        path=directory/receipt["file"]
        assert digest(path)==receipt["sha256"]
        frames.append(pl.read_parquet(path))
    template=pl.read_parquet(TEMPLATE)
    assert len(template)==2904806 and all(df.schema==template.schema and df.select(KEYS).equals(template.select(KEYS)) for df in frames)
    b,g,o=[df["score"].to_numpy() for df in frames]
    long=template.select(pl.len().over("feed_id")>=120).to_series().to_numpy()
    assert np.array_equal(b[~long],g[~long]) and np.array_equal(b[~long],o[~long])
    score=composed(b,g,o,long,report["order_scale"])
    frame=frames[0].with_columns(pl.Series("score",score))
    with tempfile.TemporaryDirectory(dir=HERE) as work:
        path=Path(work)/FILE
        write_submission(frame,TEMPLATE,path)
        check=pl.read_parquet(path)
        assert check.schema==template.schema and check.select(KEYS).equals(template.select(KEYS))
        assert np.array_equal(score.view("u4"),check["score"].to_numpy().view("u4"))
        assert np.array_equal(score[~long].view("u4"),b[~long].view("u4"))
        path.replace(HERE/FILE)
    order_report=test_order(frames[0],check)
    assert order_report["changed_short_feeds"]==0
    (HERE/"test-order.json").write_text(json.dumps(order_report,indent=2)+"\n")
    note=dict(file=FILE,sha256=digest(HERE/FILE),template_sha=digest(TEMPLATE),parent_public=0.3727161009,
              rows=len(b),feeds=template["feed_id"].n_unique(),long_feeds=template.filter(pl.Series(long))["feed_id"].n_unique(),
              protected_rows=int((~long).sum()),public_score=None,parents=[old["sha256"],graph_card["sha256"],order_card["sha256"]])
    (HERE/"submission.json").write_text(json.dumps(note,indent=2)+"\n")
    return note


if __name__=="__main__":
    result=validate()
    print([(k,w["compared_with"]["base"]["delta"]) for k,w in result["waves"].items()],flush=True)
    if result["accepted"]: print(release(result),flush=True)
