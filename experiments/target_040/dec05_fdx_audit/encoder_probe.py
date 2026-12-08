"""Measure the actual intermediate all_id64 encoder against the earlier local proxy."""
import gc
import hashlib
import io
import json
from pathlib import Path
import tomllib
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import polars as pl
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.features.trajectory_encoder import train
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.training.finetune import check_folds, user_folds

from ..dec04_ensemble.mixer import layout
from ..dec04_signal.fit import center, fit
from ..dec04_stack.scores import official_report
from ..dec04_terminal.teacher import normalize
from ..fdx16p20 import encoder_scoring, kaggle_cold
from ..fdx_pilot import blend, verify
from ..fdx_pilot.adapt import temporal_split
from .replay import C, FULL, HOST, OUT, UPSTREAM

FIELDS = ["fe", "new", "hmax32"]
ROOT = OUT / "encoder1255"
POINTER = HOST / "fdx16p20/encoder/resume-native/all_id64/current.json"
ALPHAS = (0., .25, .5, 1.)
OLD = C / "trajectory/causal-65536/encoder192/step-6336"


def restore():
    device = torch.device("cpu")
    ref = C/"kaggle-fdx/corpus-dataset"
    content = C/"fdx16p20/compact-content/a8e18684a4e7"
    cfg = tomllib.loads((UPSTREAM/"configs/recipes/encoder.toml").read_text())
    def array(file):
        return np.load(file, mmap_mode="r")
    items = encoder_scoring.ScoringItems(device, array(ref/"item_cnt.npy"), array(ref/"category.npy"),
                                        array(content/"rows.npy"), array(content/"index.npy"),
                                        array(HOST/"fdx16p20/encoder/item_has2.npy"), cfg["model"]["min_item_count"])
    files = json.loads(POINTER.read_text())
    sig = blend.sha256(POINTER)
    assert sig == "5ed3a323a3b22c88cce81eb14b12de8e7cd6638e0bf8c64a76f0ad32db2612f1"
    assert files["identity"]["model"] == "all_id64" and files["step"] == 1255
    initial = json.loads((Path(__file__).parents[1]/"fdx16p20/kaggle-initial-id64.json").read_text())
    torch.manual_seed(initial["seed"])
    model = train.build_model(items.n_id, cfg["model"], cfg["variants"]["id64"])
    kaggle_cold.check_seed(model, {"id_emb.weight":dict(shape=[initial["rows"],initial["columns"]],
                                                       sha256=initial["sha256"])})
    print("verified seed, restoring",len(files["sha256"]),"files",flush=True)
    # A single bounded read of each native archive verifies its hash and deserializes those same bytes.
    restored = 0
    def tensor(file, expected):
        nonlocal restored
        blob = io.BytesIO()
        hasher = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda:stream.read(128 << 10), b""):
                hasher.update(block)
                blob.write(block)
        if hasher.hexdigest() != expected:
            raise ValueError(f"Different encoder payload at {file}")
        restored += 1
        if restored % 25 == 0:
            print("restored",restored,"of",len(files["sha256"]),flush=True)
        blob.seek(0)
        return torch.load(blob, weights_only=True, map_location="cpu")
    with patch.object(kaggle_cold, "load_verified_tensor", tensor):
        kaggle_cold.overlay_weights(model,[POINTER],files["identity"])
    print("restored original encoder",flush=True)
    return model,items


def encode(model, items, split):
    t, _, _, _ = layout(split)
    rows = int(t["M"].sum())
    tmp = ROOT/f"{split}.pending.npy"
    progress = ROOT/f"{split}.progress.json"
    first = json.loads(progress.read_text())["completed_feeds"] if progress.exists() and tmp.exists() else 0
    assert 0 <= first <= len(t) and (first % 192 == 0 or first == len(t))
    matrix = np.lib.format.open_memmap(tmp, mode="r+" if first else "w+", dtype="f4", shape=(rows,len(FIELDS)))
    assert matrix.shape == (rows,len(FIELDS)) and matrix.dtype == np.float32
    seen = int(t["M"][:first].sum())
    for i, (idx, values) in enumerate(encoder_scoring.chunks(model,items,split,np.arange(first,len(t)),192,
                                                              similarity_rows=256,candidate_rows=8192)):
        assert np.array_equal(idx, np.arange(seen, seen+len(idx)))
        v = np.column_stack([values[k] for k in FIELDS])
        assert np.isfinite(v).all()
        matrix[idx] = v
        seen += len(idx)
        matrix.flush()
        pending = progress.with_suffix(".pending")
        pending.write_text(json.dumps({"completed_feeds":min(first+(i+1)*192,len(t))}))
        pending.replace(progress)
        if i%10 == 0:
            print("encoder",split,first//192+i,"/",(len(t)+191)//192,seen,flush=True)
    assert seen == rows
    del matrix
    tmp.replace(ROOT/f"{split}.npy")
    progress.unlink(missing_ok=True)


def design(split, table, rowfeed, keys):
    target_keys = pl.DataFrame({"feed_id":keys[:,0], "item_id":keys[:,1]})
    old = target_keys.join(pl.read_parquet(OLD/f"{split}.parquet",columns=["feed_id","item_id",*FIELDS]),
                           on=["feed_id","item_id"],how="left",validate="1:1",maintain_order="left")
    assert old.height == len(rowfeed) and not old.null_count().to_numpy().any()
    src = np.load(ROOT/f"{split}.npy")
    n = table["M"].to_numpy()
    a = center(old.select(FIELDS).to_numpy(),n)
    b = center(src,n)
    return dict(local=a, original=b, both=np.column_stack([a,b]))


def aligned(split):
    t, off, n, g = layout(split)
    keys = np.column_stack([t["feed_id"].to_numpy()[g],np.load(blend.FLAT/f"{split}/cand_item_id.npy")])
    return t, off, n, g, keys


def validate_corpus():
    store = HOST / "fdx16p20/encoder"
    sp, ids = (np.load(store / (k+".npy"), mmap_mode="r") for k in ("seq_split","seq_fidx"))
    labelled = pl.concat([read_feeds(s).select("user_id","timestamp","fidx","H").with_columns(
        pl.lit(c).alias("split")) for c,s in enumerate(("val","test"),1)])
    known = labelled.filter(pl.col("user_id")>0)
    earliest = known.sort(["timestamp","split","fidx"]).unique("user_id",keep="first")
    earliest = earliest.filter(pl.col("H")>0).select("split","fidx")
    anonymous = labelled.filter((pl.col("user_id")==0) & (pl.col("H")>0)).select("split","fidx")
    expected = pl.concat([earliest,anonymous])
    for c in (1,2):
        np.testing.assert_array_equal(np.sort(ids[sp==c]),np.sort(expected.filter(pl.col("split")==c)["fidx"].to_numpy()))
    assert read_feeds("train")["timestamp"].max() < labelled["timestamp"].min()
    return {"selected_known_eval_histories":len(earliest),"anonymous_eval_histories":len(anonymous),
            "known_buyers_with_later_eval_snapshot_in_corpus":0,"all_train_timestamps_before_val_test":True}


def evaluate(split_test):
    tab, off, n, g, keys = aligned("val")
    X = design("val",tab,g,keys)
    anchor = np.load(FULL/"fdx-val.npy")
    lab = verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent,flat=blend.FLAT),tab,g,keys)
    y = lab["target"].to_numpy()
    _, ids, waves = temporal_split()
    fitmask = np.isin(np.arange(len(n)),ids)
    users = tab["user_id"].to_numpy()
    feeds = tab["feed_id"].to_numpy()
    tests = read_feeds("test")["user_id"].to_numpy()
    good_train = ~np.isin(users,tests[tests>0])
    folds = user_folds(users,5)
    check_folds(users,folds)
    score_masks = dict(all=np.ones(len(n),bool),**waves)
    metric = lambda s: ndcg_per_feed(s, y, off, n)
    base = metric(anchor)
    reports, selection = {}, {}
    oof_scores, temporal_scores, test_weights = {},{},{}
    for name,x in X.items():
        w = fit(x,anchor,y,n,fitmask)
        residual = (x@w).astype("f4")
        grid = {alpha:float(metric(anchor+alpha*residual)[waves["early"]].mean()) for alpha in ALPHAS}
        alpha = max(grid,key=grid.get)
        tpred = anchor + alpha*residual
        oof = np.full(len(y),np.nan,"f4")
        weights = []
        for fit_ids,val_ids in folds:
            trained = np.isin(np.arange(len(n)),fit_ids) & good_train
            face = np.isin(np.arange(len(n)),val_ids)[g]
            coeff = fit(x,anchor,y,n,trained)
            weights.append(coeff)
            oof[face] = anchor[face] + alpha*(x[face]@coeff)
        assert np.isfinite(oof).all()
        oof_report,sig=official_report(lab,oof,tab,g,score_masks)
        temp_report,_=official_report(lab,tpred,tab,g,waves)
        temporal_scores[name] = tpred
        oof_scores[name] = oof
        test_weights[name] = alpha*np.mean(weights,axis=0)
        reports[name] = dict(early_grid=grid,alpha=alpha,temporal=temp_report,oof=oof_report,
                             temporal_weights=w.tolist(),test_weights=test_weights[name].tolist())
        selection[name] = grid[alpha]
    chosen = max(selection,key=selection.get)
    historical = HOST / "dec04_ensemble/historical-independent"
    base_oof = normalize(np.load(historical/"oof-val.npy"), n)
    base_time = normalize(np.load(historical/"temporal-val.npy"), n)
    # Transfer only the change in normalized FDX ranking. Each stage uses its matching cross-fitted predictions.
    change_time = normalize(temporal_scores[chosen],n) - normalize(anchor,n)
    change_oof = normalize(oof_scores[chosen],n) - normalize(anchor,n)
    hist_grid = {w:float(metric(base_time+w*change_time)[waves["early"]].mean()) for w in ALPHAS}
    hist_w = max(hist_grid,key=hist_grid.get)
    hist_time = base_time+hist_w*change_time
    hist_oof = base_oof+hist_w*change_oof
    hist_report = {}
    for wave,new,base_scores,m in (("late",hist_time,base_time,waves["late"]),("all_oof",hist_oof,base_oof,score_masks["all"])):
        per_new,per_base=metric(new),metric(base_scores)
        hist_report[wave]=dict(ndcg=float(per_new[m].mean()),anchor=float(per_base[m].mean()),
                               paired=blend.pair(per_new[m],per_base[m],users[m],feeds[m]))
    if hist_w:
        np.save(ROOT/"historical-oof-val.npy",hist_oof)
        np.save(ROOT/"historical-temporal-val.npy",hist_time)
    paired = {}
    for family,measured,mask in (("late",temporal_scores,waves["late"]),("all_oof",oof_scores,score_masks["all"])):
        measures = {key:metric(value) for key,value in measured.items()}
        measures["anchor"]=base
        paired[family] = {f"{left}_vs_{right}":blend.pair(measures[left][mask], measures[right][mask],
                                                         users[mask], feeds[mask])
                          for left,right in ((chosen,"anchor"),("original","local"),("both","local"))}
    raw = np.load(ROOT/"val.npy")
    old_raw = pl.DataFrame({"feed_id":keys[:,0],"item_id":keys[:,1]}).join(
        pl.read_parquet(OLD/"val.parquet",columns=["feed_id","item_id",*FIELDS]),on=["feed_id","item_id"],
        how="left",validate="1:1",maintain_order="left").select(FIELDS).to_numpy()
    head_scores = {}
    for source, values in (("original",raw),("local",old_raw)):
        head_scores[source] = {}
        for i,key in enumerate(FIELDS):
            per = metric(values[:,i])
            head_scores[source][key] = {wave:float(per[m].mean()) for wave,m in score_masks.items()}
    assert sig=="f4d726d406abaff73ec90d3d7579d4132cea1c103465b4d85cc44973875a82ec"
    report = dict(encoder="all_id64",step=1255,planned_steps=7866,pointer_sha256=blend.sha256(POINTER),
                  content="full",source_corpus="all: full train, earliest val/test history per known buyer",
                  exact_recipe_would_use="no_test for val; 10 trained trajectory encoders for full pipeline",
                  corpus_audit=validate_corpus(),
                  raw_encoder_ndcg=head_scores, official=sig,
                  anchor={wave:float(base[m].mean()) for wave,m in score_masks.items()},
                  selected_on_early=chosen,variants=reports,paired=paired,
                  historical_transfer=dict(early_grid=hist_grid,selected_weight=hist_w,waves=hist_report))
    for name,content in (("oof-val",oof_scores[chosen]),("temporal-val",temporal_scores[chosen])):
        np.save(ROOT/f"{name}.npy",content)
    if split_test:
        t,_,_,gt,tk=aligned("test")
        xt=design("test",t,gt,tk)[chosen]
        scores=np.load(FULL/"fdx-test.npy")+(xt@test_weights[chosen]).astype("f4")
        np.save(ROOT/"test-scores.npy",scores)
        report["file"]=blend.serialize_submission(ROOT/"submission.parquet",scores,tk,blend.TEMPLATE)
        if hist_w:
            tn=t["M"].to_numpy()
            test_anchor=np.load(FULL/"fdx-test.npy")
            mixed=normalize(np.load(historical/"test.npy"),tn)+hist_w*(normalize(scores,tn)-normalize(test_anchor,tn))
            np.save(ROOT/"historical-test.npy",mixed)
            report["historical_transfer"]["file"]=blend.serialize_submission(ROOT/"submission-historical.parquet",mixed,tk,blend.TEMPLATE)
    Path(__file__).with_name("encoder-results.json").write_text(json.dumps(report,indent=2)+"\n")
    print("encoder selection",chosen,selection,reports[chosen],flush=True)
    return chosen,selection


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    ROOT.mkdir(exist_ok=True,parents=True)
    model = items = None
    if not (ROOT/"val.npy").is_file():
        model, items = restore()
        encode(model, items, "val")
    selected, levels = evaluate(False)
    if selected != "local" and levels[selected] > levels["local"]:
        if not (ROOT/"test.npy").is_file():
            if model is None: model,items = restore()
            encode(model,items,"test")
        del model,items
        gc.collect()
        evaluate(True)


if __name__=="__main__":
    main()
