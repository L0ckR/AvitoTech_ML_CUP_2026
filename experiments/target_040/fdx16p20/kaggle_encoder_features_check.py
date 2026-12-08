"""Check the temporal feature conversion against the release on a real checkpoint scoring sample."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import polars as pl
from avito_ranker import paths
from avito_ranker.data.flatten import feed_offsets, rows_of_feeds
from avito_ranker.features import finetune_extras
from avito_ranker.features.trajectory_encoder import files, inputs, score

from . import kaggle_encoder_features as features
from .storage import digest


def variant_scores(values, key, model, content, original_rows):
    """Distinct diagnostic variants built from measured raw scores, without impersonating a fitted model."""
    variant = int(model.endswith("128_bias"))
    corpus = model.split("_id")[0]
    group = ("all","no_test",*features.WINDOWS).index(corpus)
    weight = 0.03*variant + 0.008*group + 0.004*(content=="full")
    if weight == 0:
        return values
    jitter = ((original_rows%17).astype(np.float32)-8)/20
    factor = np.float32(1-weight if key.startswith(("hmax","idmax")) else 1+weight)
    return np.where(values==-2,values,values*factor+np.float32(weight)*jitter).astype(np.float32)


def table_fixture(reference, official, work):
    with np.load(reference, allow_pickle=False) as archive:
        real = {key:archive[key] for key in files.SCORE_KEYS}
        fidx, original = archive["fidx"], archive["candidate_rows"]
    table = pl.read_parquet(official/"flat/test/feeds.parquet")[fidx]
    sizes = table["M"].to_numpy().astype(np.int64)
    row_ids = rows_of_feeds(table["cand_off"].to_numpy().astype(np.int64),sizes)
    np.testing.assert_array_equal(row_ids,original)
    first = feed_offsets(sizes)
    table = table.with_columns(pl.Series("fidx",np.arange(len(table),dtype=np.int32)),
                               pl.Series("cand_off",first))
    for split in ("train","val","test"):
        dest = work/"flat"/split
        dest.mkdir(parents=True)
        table.write_parquet(dest/"feeds.parquet")
    np.save(work/"flat/train/cand_fidx.npy",np.repeat(np.arange(len(table),dtype=np.int32),sizes))
    ordered = np.arange(len(table),dtype=np.int64)
    sample_feeds = 37
    populations = {"val":ordered,"test":ordered}
    for i,window in enumerate(features.WINDOWS,1):
        selected = ordered[ordered%4==i]
        dest = work/window
        dest.mkdir()
        np.save(dest/"window_feeds.npy",selected)
        populations[window] = selected
        populations[window+"_sample"] = np.sort(np.random.default_rng(score.SAMPLE_SEED).choice(selected,sample_feeds,replace=False))
    targets, candidate_ids = {}, {}
    for name,selected in populations.items():
        rows = rows_of_feeds(first[selected],sizes[selected])
        targets[name] = dict(feeds=len(selected),rows=len(rows),feed_indices_sha256=features.sha_rows(selected),
                             candidate_rows_sha256=features.sha_rows(rows))
        candidate_ids[name] = rows
    covered = np.repeat(ordered%4!=0,sizes)
    np.save(work/"train-presence.npy",np.packbits(covered,bitorder="little"))
    manifest = work/"fdx-encoder-layout.json"
    layout = dict(sample_feeds=sample_feeds,targets=targets,splits={"train":{"rows":len(row_ids)}})
    manifest.write_text(json.dumps(layout))
    return manifest, layout, candidate_ids, real, row_ids, covered


def make_scores(work,candidates,real,original):
    locations = {}
    for target in ("test","val",*features.WINDOWS):
        for model,pairs in features.source_plan(target).items():
            mapping = locations.setdefault(model,{})
            for content,population in pairs:
                folder = work/"diagnostic-scores"/model/"scores"/content/population
                mapping[content,population] = folder
                if folder.exists():
                    continue
                folder.mkdir(parents=True)
                idx = candidates[population]
                for key,values in real.items():
                    np.save(folder/(key+".npy"),variant_scores(values[idx],key,model,content,original[idx]))
    return locations


def verify_parent_rejection(work,target,locations,layout,source):
    model = "all_id64"
    folder = work/"diagnostic-scores"/model
    entry = dict(model=model,step=source["checkpoint_step"],completion_sha256=source["checkpoint_sha256"],
                 native_device_check={key:0.0 for key in files.SCORE_KEYS},targets={})
    for content,population in features.source_plan(target)[model]:
        loc = locations[model][content,population]
        entry["targets"][content+"/"+population] = dict(**layout["targets"][population],
                                                        files={k:digest(loc/(k+".npy")) for k in files.SCORE_KEYS})
    receipt = folder/"diagnostic-score-receipt.json"
    receipt.write_text(json.dumps(entry))
    proof = dict(step=entry["step"],completion_sha256=entry["completion_sha256"],sha256=digest(receipt))
    features.check_scores(model,target,receipt,proof,layout)
    wrong_order = dict(layout,targets={**layout["targets"],target:{**layout["targets"][target],"candidate_rows_sha256":"0"*64}})
    checks = ((model,{**proof,"step":7866},layout),("all_id128_bias",proof,layout),(model,proof,wrong_order))
    for name,expected,roster in checks:
        try:
            features.check_scores(name,target,receipt,expected,roster)
        except ValueError:
            continue
        raise AssertionError("An incomplete model, wrong variant or candidate order passed verification")


def replay(reference, score_marker, official, output):
    proof = json.loads(score_marker.read_text())
    if digest(reference) != proof["reference_file_sha256"] or proof["model"]!="all_id64" or proof["content"]!="partial":
        raise ValueError("Unexpected real checkpoint sample")
    output.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory() as temp:
        work = Path(temp)
        manifest, layout, rows, real, original, covered = table_fixture(reference,official,work)
        if len(original)!=proof["rows"] or features.sha_rows(original)!=proof["candidate_rows_sha256"]:
            raise ValueError("Different official sample rows")
        locations = make_scores(work,rows,real,original)
        verify_parent_rejection(work,"test",locations,layout,proof)
        config = work/"paths.toml"
        features.score_config(work,locations,config)
        arrays, blocks, parents, counts = {}, {}, {}, {}
        try:
            with patch.dict(os.environ,{"AVITO_PATHS":str(config)}):
                paths._table.cache_clear()
                for target in ("test","val",*features.WINDOWS):
                    native = layout["targets"][target]
                    values = features.native_columns(target,layout["sample_feeds"],native)
                    dest = work/("out-"+target)
                    dest.mkdir()
                    hashes = features.write_columns(target,values,native["rows"],dest)
                    if target in features.WINDOWS:
                        block = dest/("fdx-features-"+target+".json")
                        block.write_text(json.dumps(dict(target=target,rows=native["rows"],files=hashes,layout_sha256=digest(manifest))))
                        blocks[target], parents[target] = block, {"sha256":digest(block)}
                    else:
                        expected = {**inputs.ranker_inputs(target,layout["sample_feeds"]), **finetune_extras.encoder_columns(target)}
                        for key in expected:
                            np.testing.assert_array_equal(np.load(dest/(key+".npy")).view(np.uint32),expected[key].view(np.uint32))
                            arrays[target+"_"+key] = expected[key]
                        # Independent checks for model routing and sentinel handling on the real sample.
                        if target=="test":
                            manual = (real["fe"]+variant_scores(real["fe"],"fe","all_id128_bias","partial",original))/2
                            np.testing.assert_array_equal(values["pre_fe"],manual)
                        np.testing.assert_array_equal(np.isnan(values["pre_hmax32_c"]),real["hmax32"]==-2)
                        np.testing.assert_array_equal(values["pre_idmax32_has"],(real["idmax32"]!=-2).astype(np.float32))
                        counts[target] = len(hashes)
                dest = work/"joined"
                dest.mkdir()
                joined = features.join_blocks(manifest,layout,blocks,parents,dest)
                expected = inputs.ranker_inputs("train",layout["sample_feeds"])
                for key in expected:
                    actual = np.load(dest/(key+".npy"))
                    np.testing.assert_array_equal(actual.view(np.uint32),expected[key].view(np.uint32))
                    np.testing.assert_array_equal(np.isfinite(actual),covered)
                    arrays["train_"+key] = actual
                counts["train"] = len(joined)
        finally:
            paths._table.cache_clear()
        out = output/"native-feature-check.npz"
        np.savez_compressed(out,**arrays)
        record = dict(experiment="diagnostic transforms of real checkpoint scores", model=proof["model"],
                      step=proof["checkpoint_step"], real_rows=len(original), real_feeds=proof["feeds"],
                      original_score_sha256=digest(reference), diagnostic_train_covered_rows=int(covered.sum()),
                      checked_columns=counts, native_bit_equal=True, rejected=["incomplete step","wrong model","reordered rows"],
                      output_sha256=digest(out))
        (output/"fdx-encoder-feature-check.json").write_text(json.dumps(record,indent=2)+"\n")
        print(record,flush=True)


def main():
    mount = Path("/kaggle/input")
    source = list(mount.rglob("fdx-score-check.json"))
    layout = list(mount.rglob("fdx-encoder-layout.json"))
    if (len(source)!=1 or len(layout)!=1 or digest(source[0])!=os.environ["FDX_CHECKPOINT_SCORE_SHA"]
            or digest(layout[0])!=os.environ["FDX_LAYOUT_SHA"]):
        raise ValueError("Different diagnostic parents")
    features.checked_layout(layout[0])
    replay(source[0].with_name("reference-scores.npz"),source[0],layout[0].parent,Path("/kaggle/working"))


if __name__ == "__main__":
    main()
