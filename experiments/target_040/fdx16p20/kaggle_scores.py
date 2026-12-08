"""Build the native scoring tables and compare six real checkpoint outputs on an official test roster."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory
import tomllib
from unittest.mock import patch

import numpy as np
import polars as pl
import torch
from avito_ranker.features.trajectory_encoder import files, score, train
from avito_ranker.model.blocks import tf32_matmul
from avito_ranker.paths import _table

from . import encoder_memory, encoder_scoring
from .encoder_resume import NATIVE_SHA
from .kaggle_cold import check_seed, checked_marker, overlay_weights, restore_weights
from .kaggle_encoder import checkpoint_chain, extend_chain, marker, write_record
from .kaggle_trajectory_inputs import signature
from .storage import digest, read_payload


FLAT_FIELDS = ("cand_item_id","hist_item_id","hist_event_type","hist_event_source")


def verified_copy(source, expected_sha, scratch):
    file = scratch/(expected_sha+"-"+source.name)
    if not file.is_file():
        pending = file.with_suffix(".pending")
        sha = hashlib.sha256()
        with read_payload(source,0) as (stream,_),pending.open("wb") as out:
            for block in iter(lambda:stream.read(8<<20),b""):
                sha.update(block)
                out.write(block)
        if sha.hexdigest() != expected_sha:
            raise ValueError(f"Scoring input differs from its verified source: {source.name}")
        pending.replace(file)
    return file


def table_array(source, expected_sha, scratch):
    return np.load(verified_copy(source,expected_sha,scratch),mmap_mode="r")


def scoring_items(device, corpus_file, recipe, scratch, full=None, counts=None):
    corpus = json.loads(corpus_file.read_text())
    def native(name):
        filename = name+".npy"
        return table_array(corpus_file.parent/filename,corpus["files"][filename]["sha256"],scratch)
    count = native("item_cnt") if counts is None else table_array(
        counts.parent/"item_cnt.npy",json.loads(counts.read_text())["item_cnt"]["sha256"],scratch)
    if full is None:
        rows,index,has = (native(n) for n in ("rows","index","item_has"))
    else:
        record = json.loads(full.read_text())
        rows,index,has = (table_array(full.parent/(n+".npy"),sha,scratch) for n,sha in zip(
            ("rows","index","item_has"),[*record["sha256"],record["mask_sha256"]],strict=True))
    return encoder_scoring.ScoringItems(device,count,native("category"),rows,index,has,recipe["model"]["min_item_count"])


def flat_config(trajectory, scratch, splits, windows=None):
    manifest = json.loads(trajectory.read_text())
    flat = scratch/"score-flat"
    for split in splits:
        expected = manifest[split]
        dest = flat/split
        dest.mkdir(parents=True,exist_ok=True)
        for name in ("feeds.parquet",*(k+".npy" for k in FLAT_FIELDS)):
            shutil.copyfile(trajectory.parent/split/name,dest/name)
        observed = signature(dest,fields=FLAT_FIELDS)
        if observed != dict(feeds=expected["feeds"],feed_columns=expected["feed_columns"],
                            arrays={k:expected["arrays"][k] for k in FLAT_FIELDS}):
            raise ValueError(f"Wrong trajectory rows for {split}")
    config = scratch/"paths.toml"
    config.write_text("[data]\nflat = "+json.dumps(str(flat))+"\n[encoder.corpus]\n"+
                      "".join(f"{k} = {json.dumps(str(v))}\n" for k,v in (windows or {}).items()))
    os.environ["AVITO_PATHS"] = str(config)
    _table.cache_clear()


def check_feeds(table):
    m,h = (table[k].to_numpy() for k in ("M","H"))
    mandatory = np.unique(np.r_[0,len(table)-1,np.argmin(m),np.argmax(m),np.argmax(h),np.flatnonzero(h==0)[:8]])
    pool = np.setdiff1d(np.arange(len(table)),mandatory,assume_unique=True)
    selected = np.random.default_rng(22).choice(pool,896-len(mandatory),replace=False)
    return np.sort(np.r_[mandatory,selected])


def compare(model, items, feeds, output):
    with patch.object(score,"FeedChunk",encoder_scoring.FeedChunk):
        reference = score.score_feeds(model,items,"test",feeds,30_000)
    # Keep the production batch sizes. This sample spans two native history
    # batches and several blocks of candidate-history comparisons.
    parts = list(encoder_scoring.chunks(model,items,"test",feeds,30_000))
    candidate_rows = score.candidate_rows("test",feeds)
    np.testing.assert_array_equal(np.concatenate([idx for idx,_ in parts]),candidate_rows)
    result = {}
    for k,expected in reference.items():
        actual = np.concatenate([p[k] for _,p in parts])
        if actual.shape!=candidate_rows.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError(f"Invalid real checkpoint scores for {k}")
        delta = np.abs(expected-actual)
        result[k] = dict(max_abs=float(delta.max()),different=int(np.count_nonzero(delta)),
                         reference_sha256=hashlib.sha256(expected.tobytes()).hexdigest())
        if k in ("hmax32","hmax8","idmax32") and not np.array_equal(actual==-2,expected==-2):
            raise ValueError(f"Missing-history sentinel changed for {k}")
    np.savez(output/"reference-scores.npz",fidx=feeds,candidate_rows=candidate_rows,**reference)
    return result,candidate_rows


def checkpoint_check(mounts, scratch, output, source):
    recipe_file = source/"configs/recipes/encoder.toml"
    recipe = tomllib.loads(recipe_file.read_text())
    corpus = checked_marker(mounts,"fdx-corpus.json",os.environ["FDX_CORPUS_SHA"])
    trajectory = checked_marker(mounts,"fdx-trajectory-flat.json",os.environ["FDX_TRAJECTORY_SHA"])
    flat_config(trajectory,scratch,("test",))
    items = scoring_items(torch.device("cpu"),corpus,recipe,scratch)
    chain = checkpoint_chain(mounts,scratch,os.environ["FDX_BASE_SHA"],1)
    base = json.loads(chain[0].read_text())
    ident = base["identity"]
    if (ident["model"]!="all_id64" or base["step"]!=1255 or ident["recipe"]!=digest(recipe_file) or
            ident["trainer"]!=NATIVE_SHA or digest(Path(train.__file__))!=NATIVE_SHA or
            ident["torch"].split("+")[0]!=str(torch.__version__).split("+")[0]):
        raise ValueError("Wrong real checkpoint or trainer")
    seed = json.loads((source/"initial-id64.json").read_text())
    torch.manual_seed(seed["seed"])
    model = train.build_model(items.n_id,recipe["model"],recipe["variants"]["id64"])
    check_seed(model,{"id_emb.weight":dict(shape=[seed["rows"],seed["columns"]],sha256=seed["sha256"])})
    print(f"Restoring the scoring weights at step {base['step']}",flush=True)
    overlay_weights(model,chain,ident)
    table = pl.read_parquet(trajectory.parent/"test/feeds.parquet")
    feeds = check_feeds(table)
    print(f"Scoring {len(feeds)} official test feeds with both implementations",flush=True)
    fields,rows = compare(model,items,feeds,output)
    report = dict(checkpoint_step=base["step"],checkpoint_sha256=digest(chain[0]),device="cpu",
                  torch=str(torch.__version__),content="partial",model=ident["model"],feeds=len(feeds),rows=len(rows),
                  empty_histories=int((table["H"].to_numpy()[feeds]==0).sum()),
                  candidate_rows_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),scores=fields,
                  reference_file_sha256=digest(output/"reference-scores.npz"))
    write_record(output/"fdx-score-check.json",report)
    print(json.dumps(report),flush=True)
    if max(v["max_abs"] for v in fields.values())>2e-5:
        raise ValueError("Streaming scores differ from the released scorer on this CPU")


def final_model(name, mounts, scratch, recipe, spec, terminal, device):
    corpus,variant = score.split_model_name(name)
    receipt = json.loads(terminal.read_text())
    if receipt["model"]!=name or receipt["step"]!=spec["logical_steps"] or receipt["logical_steps"]!=receipt["step"]:
        raise ValueError("The scoring job requires a completed encoder")
    if name=="all_id64":
        weights = verified_copy(terminal.with_name("ckpt_v3.pt"),receipt["weights_sha256"],scratch)
        model = encoder_scoring.stored_model(weights,spec["id_rows"]-1,recipe,variant,device)
    else:
        anchor = marker(mounts,"fdx-seed.json")
        base = json.loads(anchor.read_text())
        if (receipt["format"]!="seed+optimizer-deltas" or receipt["base_sha256"]!=digest(anchor) or
                base["sparse"]!=spec["sparse"] or base["identity"]["model"]!=name or
                base["identity"]["trainer"]!=NATIVE_SHA or base["seed"]!=recipe["training"]["seed"] or
                base["identity"]["recipe"]!=digest(Path(os.environ["FDX_SOURCE"])/"configs/recipes/encoder.toml")):
            raise ValueError("Invalid seed or weight lineage for final scoring")
        chain = extend_chain(mounts,anchor,int(receipt["segment"])+1)
        if digest(chain[-1])!=receipt["pointer_sha256"]:
            raise ValueError("The mounted final optimizer generation changed")
        torch.manual_seed(base["seed"])
        model = train.build_model(spec["id_rows"]-1,recipe["model"],recipe["variants"][variant])
        restore_weights(model,chain)
        model = encoder_memory.move_model(model,device)
    return model


def device_check(model, items, split, feeds):
    _,chunk = next(encoder_scoring.feed_chunks(items.tab.device,split,feeds[:64],64))
    with tf32_matmul(True,cudnn=True):
        expected = score.score_chunk(model,items,chunk)
        actual = encoder_scoring.score_chunk(model,items,chunk)
    errors = {k:float(np.abs(expected[k]-actual[k]).max()) for k in files.SCORE_KEYS}
    if not all(np.isfinite(list(errors.values()))) or max(errors.values())>2e-5:
        raise ValueError(f"The native device check differs: {errors}")
    return errors


def production(mounts, scratch, output, source):
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("Final scoring needs the requested CUDA accelerator")
    name = os.environ["FDX_SCORE_MODEL"]
    corpus,_ = score.split_model_name(name)
    recipe = tomllib.loads((source/"configs/recipes/encoder.toml").read_text())
    spec = json.loads((source/"encoder-seeds.json").read_text())["models"][name]
    if digest(Path(train.__file__))!=NATIVE_SHA:
        raise ValueError("The released encoder trainer changed")
    terminal = checked_marker(mounts,"fdx-complete.json",os.environ["FDX_COMPLETE_SHA"])
    trajectory = checked_marker(mounts,"fdx-trajectory-flat.json",os.environ["FDX_TRAJECTORY_SHA"])
    full = checked_marker(mounts,"fdx-full-content.json",os.environ["FDX_FULL_SHA"])
    windows = {}
    for window,sha in json.loads(os.environ["FDX_WINDOWS"]).items():
        proof = checked_marker(mounts,f"fdx-{window}.json",sha)
        source_feeds = proof.with_name("window_feeds.npy")
        if digest(source_feeds)!=json.loads(proof.read_text())["files"]["window_feeds.npy"]["sha256"]:
            raise ValueError(f"Different scoring roster for {window}")
        windows[window] = proof.parent
    corpus_file = checked_marker(mounts,"fdx-corpus.json" if corpus in ("all","no_test") else f"fdx-{corpus}.json",
                                 os.environ["FDX_CORPUS_SHA"])
    counts = checked_marker(mounts,"fdx-no-test-counts.json",os.environ["FDX_COUNTS_SHA"]) if corpus=="no_test" else None
    plan = runpy.run_path(str(source/"scripts/03_train_encoder.py"))["scoring_plan"](name,recipe["scoring"])
    splits = sorted({target if target in ("val","test") else "train" for _,target,_ in plan})
    flat_config(trajectory,scratch,splits,windows)
    model = final_model(name,mounts,scratch,recipe,spec,terminal,device)
    report = dict(model=name,step=spec["logical_steps"],completion_sha256=digest(terminal),
                  torch=str(torch.__version__),gpu=torch.cuda.get_device_name(device),targets={})
    items = current = None
    for content,target,native_chunk in plan:
        if current!=content:
            del items
            items = scoring_items(device,corpus_file,recipe,scratch,full if content=="full" else None,counts)
            if items.n_id!=spec["id_rows"]-1:
                raise ValueError(f"Different ID vocabulary for {name} {content}")
            current = content
        split,feed_ids = score.target_feeds(target,recipe["scoring"]["sample_feeds"])
        if not report["targets"]:
            report["native_device_check"] = device_check(model,items,split,feed_ids)
        folder = output/"scores"/content/target
        record = encoder_scoring.write_target(model,items,split,feed_ids,native_chunk,{k:folder/(k+".npy") for k in files.SCORE_KEYS})
        report["targets"][content+"/"+target] = record
        print(f"Scored {name} on {content}/{target}, {record['rows']:,} candidate rows",flush=True)
    write_record(output/"fdx-encoder-scores.json",report)


def main():
    torch.set_num_threads(min(4,len(os.sched_getaffinity(0))))
    temp = max((p for p in (Path("/kaggle/temp"),Path("/tmp")) if p.is_dir()),key=lambda p:shutil.disk_usage(p).free)
    with TemporaryDirectory(dir=temp) as scratch:
        action = production if "FDX_SCORE_MODEL" in os.environ else checkpoint_check
        action(Path("/kaggle/input"),Path(scratch),Path("/kaggle/working"),Path(os.environ["FDX_SOURCE"]))


if __name__ == "__main__":
    main()
