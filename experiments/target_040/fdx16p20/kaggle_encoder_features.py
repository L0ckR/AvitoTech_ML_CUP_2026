"""Convert terminal encoder scores into the published ranker and fine-tune inputs on Kaggle CPU."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from .storage import digest

WINDOWS = ("window1", "window2", "window3")
TARGETS = ("test", "val", *WINDOWS, "train")


def source_plan(target):
    """Required score receipts, with every content table and scoring population explicitly named."""
    if target == "train":
        return {w: [] for w in WINDOWS}
    if target not in TARGETS:
        raise ValueError(f"Unknown feature target {target}")
    required = {}
    for variant in ("id64", "id128_bias"):
        if target in ("test", "val"):
            pairs = [(content, target) for content in ("full", "partial")]
            required["all_"+variant] = pairs
            if target == "val":
                required["no_test_"+variant] = pairs
        else:
            required["all_"+variant] = [("full", target+"_sample")]
            required[target+"_"+variant] = [("full", target)]
    return required


def sha_rows(values):
    import numpy as np
    return hashlib.sha256(memoryview(np.ascontiguousarray(values, dtype="<i8")).cast("B")).hexdigest()


def checked_layout(layout):
    data = json.loads(layout.read_text())
    for relative, expected in data["files"].items():
        if digest(layout.parent/relative) != expected:
            raise ValueError(f"Changed layout file {relative}")
    return data


def check_scores(model, target, file, expected, layout):
    import numpy as np
    from avito_ranker.features.trajectory_encoder.files import SCORE_KEYS

    record = json.loads(file.read_text())
    if (record["model"] != model or record["step"] != expected["step"]
            or record["completion_sha256"] != expected["completion_sha256"] or digest(file) != expected["sha256"]):
        raise ValueError(f"Incorrect final weights or scores for {model}")
    errors = record["native_device_check"]
    if set(errors) != set(SCORE_KEYS) or not all(0 <= v <= 2e-5 for v in errors.values()):
        raise ValueError(f"Different native scoring check for {model}")
    locations = {}
    for content, population in source_plan(target)[model]:
        entry = record["targets"][content+"/"+population]
        if any(entry[k] != value for k, value in layout["targets"][population].items()):
            raise ValueError(f"Different candidate order for {model} {population}")
        if set(entry["files"]) != set(SCORE_KEYS):
            raise ValueError(f"Incomplete scores for {model} {content}/{population}")
        folder = file.parent/"scores"/content/population
        for name, sha in entry["files"].items():
            source = folder/(name+".npy")
            scores = np.load(source, mmap_mode="r", allow_pickle=False)
            if (scores.dtype != np.float32 or scores.shape != (entry["rows"],) or digest(source) != sha
                    or any(not np.isfinite(scores[i:i+1_000_000]).all() for i in range(0,len(scores),1_000_000))):
                raise ValueError(f"Invalid {model} {content}/{population}/{name}")
        locations[content, population] = folder
    return locations


def score_config(flat, locations, dest):
    lines = ["[data]", "flat = "+json.dumps(str((flat/"flat").resolve())), "[encoder.corpus]"]
    for window in WINDOWS:
        lines.append(window+" = "+json.dumps(str((flat/window).resolve())))
    sections = defaultdict(dict)
    for model, pairs in locations.items():
        for pair, folder in pairs.items():
            sections[pair][model] = str((folder/"{key}.npy").resolve())
    for (content,population), entries in sections.items():
        lines.append(f"[encoder.scores.{content}.{population}]")
        lines.extend(name+" = "+json.dumps(file) for name,file in entries.items())
    dest.write_text("\n".join(lines)+"\n")


def native_columns(target, sample_feeds, expected):
    from avito_ranker.features import finetune_extras
    from avito_ranker.features.trajectory_encoder import inputs
    if target in WINDOWS:
        rows, columns = inputs._window_columns(int(target[-1]), "full", sample_feeds)
        if len(rows) != expected["rows"] or sha_rows(rows) != expected["candidate_rows_sha256"]:
            raise ValueError(f"Different candidate rows while transforming {target}")
        # The released ranker transformation is elementwise after train_columns.
        # Keep this block compact until the three chronological blocks are joined.
        with patch.object(inputs, "train_columns", return_value=columns):
            return inputs.ranker_inputs("train", sample_feeds)
    return {**inputs.ranker_inputs(target,sample_feeds), **finetune_extras.encoder_columns(target)}


def output_names(target):
    from avito_ranker.features.names import ENCODER_INPUTS, FINETUNE_EXTRAS
    extras = [k for k in FINETUNE_EXTRAS if k.startswith("pre_")] if target in ("val","test") else []
    return (*ENCODER_INPUTS, *extras)


def write_columns(target, columns, expected_rows, output):
    import numpy as np
    names = output_names(target)
    if set(columns) != set(names):
        raise ValueError(f"Incomplete set of encoder-derived features for {target}")
    stored = {}
    optional = {"pre_hmax32_c", "pre_hmax8_c", "pre_idmax32"}
    for name in names:
        values = columns[name]
        if (values.shape != (expected_rows,) or values.dtype != np.float32 or np.isinf(values).any()
                or (name not in optional and not np.isfinite(values).all())):
            raise ValueError(f"Invalid feature {name} for {target}")
        file = output/(name+".npy")
        np.save(file,values,allow_pickle=False)
        stored[name] = digest(file)
    return stored


def join_blocks(layout_file, layout, parents, expected, output):
    import numpy as np
    import polars as pl
    from avito_ranker.data.flatten import rows_of_feeds
    from avito_ranker.features.names import ENCODER_INPUTS

    rows = layout["splits"]["train"]["rows"]
    table = pl.read_parquet(layout_file.parent/"flat/train/feeds.parquet", columns=["M","cand_off"])
    sizes, first = (table[k].to_numpy().astype(np.int64, copy=False) for k in ("M","cand_off"))
    coverage = np.load(layout_file.parent/"train-presence.npy", mmap_mode="r")
    joined = {k:np.lib.format.open_memmap(output/(k+".npy"), mode="w+", dtype=np.float32, shape=(rows,))
              for k in ENCODER_INPUTS}
    for dest in joined.values():
        dest[:] = np.nan
    covered = np.zeros(len(sizes), dtype=bool)
    for window in WINDOWS:
        file = parents[window]
        entry = json.loads(file.read_text())
        native = layout["targets"][window]
        if (entry["target"] != window or entry["layout_sha256"] != digest(layout_file)
                or entry["rows"] != native["rows"] or set(entry["files"]) != set(ENCODER_INPUTS)
                or digest(file) != expected[window]["sha256"]):
            raise ValueError(f"Incorrect chronological parent {window}")
        feeds = np.load(layout_file.parent/window/"window_feeds.npy")
        if covered[feeds].any() or sha_rows(feeds) != native["feed_indices_sha256"]:
            raise ValueError(f"Invalid or overlapping temporal block {window}")
        covered[feeds] = True
        compact = {}
        for k, sha in entry["files"].items():
            src = file.parent/(k+".npy")
            buf = np.load(src,mmap_mode="r",allow_pickle=False)
            if buf.shape != (native["rows"],) or buf.dtype != np.float32 or digest(src) != sha:
                raise ValueError(f"Different {window}/{k}")
            compact[k] = buf
        at = 0
        row_hash = hashlib.sha256()
        for pos in range(0,len(feeds),8192):
            batch = feeds[pos:pos+8192]
            take = rows_of_feeds(first[batch],sizes[batch]).astype("<i8",copy=False)
            row_hash.update(memoryview(take).cast("B"))
            for k, source in compact.items():
                joined[k][take] = source[at:at+len(take)]
            at += len(take)
        if at != native["rows"] or row_hash.hexdigest() != native["candidate_rows_sha256"]:
            raise ValueError(f"Inconsistent official scatter order for {window}")
    files = {}
    for k, dest in joined.items():
        for i in range(0,rows,1_000_000):
            stop = min(i+1_000_000,rows)
            active = np.unpackbits(coverage[i//8:(stop+7)//8],bitorder="little")[:stop-i]
            values = dest[i:stop]
            if np.isinf(values).any() or not np.array_equal(np.isfinite(values),active):
                raise ValueError(f"Different candidate coverage in {k}")
        dest.flush()
        files[k] = digest(output/(k+".npy"))
    return files


def run(target, layout_file, sources, expected, output):
    from avito_ranker import paths
    layout = checked_layout(layout_file)
    if set(sources) != set(source_plan(target)) or set(sources) != set(expected):
        raise ValueError(f"Incorrect parents for {target}")
    output.mkdir(parents=True,exist_ok=True)
    if target == "train":
        rows = layout["splits"]["train"]["rows"]
        files = join_blocks(layout_file,layout,sources,expected,output)
    else:
        locations = {name:check_scores(name,target,file,expected[name],layout) for name,file in sources.items()}
        native = layout["targets"][target]
        rows = native["rows"]
        with TemporaryDirectory() as tmp:
            cfg = Path(tmp)/"paths.toml"
            score_config(layout_file.parent,locations,cfg)
            try:
                with patch.dict(os.environ, {"AVITO_PATHS":str(cfg)}):
                    paths._table.cache_clear()
                    columns = native_columns(target,layout["sample_feeds"],native)
                    files = write_columns(target,columns,rows,output)
            finally:
                paths._table.cache_clear()
    record = dict(target=target,rows=rows,files=files,parents=expected,layout_sha256=digest(layout_file))
    (output/("fdx-features-"+target+".json")).write_text(json.dumps(record,indent=2)+"\n")
    print(f"Verified {len(files)} encoder-derived columns on {rows:,} {target} rows", flush=True)
    return record


def main():
    mount = Path("/kaggle/input")
    target = os.environ["FDX_FEATURE_TARGET"]
    expected = json.loads(os.environ["FDX_FEATURE_PARENTS"])
    if target != "train":
        schedules = json.loads((Path(os.environ["FDX_SOURCE"])/"encoder-schedules.json").read_text())
        for model,item in expected.items():
            if item["step"] != schedules[model.split("_id")[0]]["logical_steps"]:
                raise ValueError(f"Incomplete training schedule for {model}")
    layout = list(mount.rglob("fdx-encoder-layout.json"))
    if len(layout) != 1 or digest(layout[0]) != os.environ["FDX_LAYOUT_SHA"]:
        raise ValueError("Different mounted encoder layout")
    pattern = "fdx-features-window*.json" if target=="train" else "fdx-encoder-scores.json"
    receipts = {digest(file):file for file in mount.rglob(pattern)}
    sources = {name:receipts[proof["sha256"]] for name,proof in expected.items()}
    run(target,layout[0],sources,expected,Path("/kaggle/working/encoder-features"))


if __name__ == "__main__":
    main()
