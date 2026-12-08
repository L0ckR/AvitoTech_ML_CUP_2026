"""Stage verified standalone-recipe inputs as directly mountable private Kaggle datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import tomllib

from .configure import RUN
from .storage import digest


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def file_link(source, target):
    source = source.resolve(strict=True)
    if target.is_symlink() or target.exists():
        if not target.samefile(source):
            raise ValueError(f"Staging entry points to a different file: {target}")
    else:
        target.symlink_to(source)


def stamped_source(stamp):
    source = Path(stamp["source"])
    stat = source.stat()
    if (stat.st_size, stat.st_mtime_ns) != (stamp["bytes"], stamp["mtime_ns"]):
        raise ValueError(f"Verified input has changed: {source}")
    return source


def checkpoint(source, target):
    pointer = (source / "current.json").read_bytes()
    record = json.loads(pointer)
    if record["identity"]["model"] != "all_id64":
        raise ValueError("Wrong model in checkpoint")
    generation = f"step-{record['step']}"
    for name in record["sha256"]:
        if Path(name).name != name:
            raise ValueError(name)
        file_link(source / generation / name, target / name)
    (target / "current.json").write_bytes(pointer)
    write_json(target / "fdx-checkpoint.json", dict(
        step=record["step"], model=record["identity"]["model"],
        pointer_sha256=hashlib.sha256(pointer).hexdigest(),
        bytes=sum((target / n).stat().st_size for n in record["sha256"]),
    ))


def corpus(target):
    config = tomllib.loads((RUN / "paths.toml").read_text())
    folder = Path(config["encoder"]["corpus"]["all"])
    lookup = RUN / "encoder-lookups" / folder.name
    hot = RUN / "encoder-hot" / folder.name
    files = {}

    def add(name, source, known_hash=None):
        file_link(source, target / name)
        files[name] = dict(bytes=source.stat().st_size, sha256=known_hash or digest(source))

    for name in ("seq_split", "seq_off", "item_cnt", "item_cnt_fe", "item_cnt_new", "item_has"):
        add(name + ".npy", folder / (name + ".npy"))
    for name in ("tok_item", "tok_et", "tok_es"):
        proof = json.loads((hot / (name + ".json")).read_text())
        stamped_source(proof["source_stamp"])
        add(name + ".npy", stamped_source(proof["copy_stamp"]), proof["sha256"])
    proof = json.loads((lookup / "relative-targets.json").read_text())
    for stamp in proof["sources"]:
        stamped_source(stamp)
    add("relative-targets.npy", stamped_source(proof["target"]), proof["sha256"])
    table = Path(config["encoder"]["content"]["partial"])
    key = hashlib.sha256(str(table.resolve()).encode()).hexdigest()[:12]
    compact = json.loads((RUN / "compact-content" / key / "verified.json").read_text())
    for stamp in compact["source"]:
        stamped_source(stamp)
    for entry, sha in zip(compact["targets"], compact["sha256"], strict=True):
        source = stamped_source(entry)
        add(source.name, source, sha)
    for name in ("category", "start-targets"):
        candidates = sorted(lookup.glob(name + "-*.npy"))
        hashes = {digest(f) for f in candidates}
        if len(hashes) != 1:
            raise ValueError(f"Ambiguous lookup {name}")
        add(name + ".npy", candidates[0], hashes.pop())
    write_json(target / "fdx-corpus.json", dict(
        corpus="all", content="partial", sequences=proof["sequences"], events=proof["events"],
        files=files, total_bytes=sum(v["bytes"] for v in files.values()),
    ))


def feature_arrays(target, family):
    config = tomllib.loads((RUN / "paths.toml").read_text())
    cache = Path(config["root"]) / config["data"]["feature_cache"]
    verified = json.loads((RUN / "cpu" / (family+".json")).read_text())
    expected_rows = {"val": 1389971, "test": 2904806}
    if family == "context":
        expected_rows = {"train": 246745836, **expected_rows}
    columns = set(verified["val"]["sha256"])
    if set(verified) != set(expected_rows) or len(columns) != (20 if family=="context" else 14):
        raise ValueError(f"Incomplete {family} feature family")
    files = {}
    for split, rows in expected_rows.items():
        entry = verified[split]
        if entry["candidates"] != rows or set(entry["sha256"]) != columns:
            raise ValueError(f"Inconsistent {family} receipt for {split}")
        for key, sha in sorted(entry["sha256"].items()):
            name = f"{split}--{key}.npy"
            source = cache / split / (key + ".npy")
            if Path(key).name != key or digest(source) != sha:
                raise ValueError(f"{family} feature changed: {split}/{key}")
            file_link(source, target / name)
            files[name] = dict(split=split, feature=key, bytes=source.stat().st_size, sha256=sha)
        print(f"Verified {len(columns)} {family} arrays for {split}, {rows:,} rows", flush=True)
    write_json(target / ("fdx-"+family+".json"), dict(
        candidates=expected_rows, files=files, total_bytes=sum(v["bytes"] for v in files.values()),
    ))


def stage(kind, target, ref, pin):
    target.mkdir(parents=True, exist_ok=True)
    if kind == "corpus":
        corpus(target)
    elif kind in ("context","finetune-static"):
        feature_arrays(target,kind)
    else:
        checkpoint(pin, target)
    write_json(target / "dataset-metadata.json", dict(
        id=ref, title=ref.split("/")[1].replace("-", " ").title(), licenses=[dict(name="other")],
    ))
    print(f"Prepared {kind} with {sum(f.stat().st_size for f in target.iterdir()):,} bytes at {target}", flush=True)


def transfer_arrays(kind, folder, ref):
    from tempfile import TemporaryDirectory
    import time
    from kaggle.api.kaggle_api_extended import KaggleApi
    from .kaggle_continue import dataset_ready
    from .kaggle_package import WORK
    from .kaggle_upload import upload
    upload(folder,WORK/"transfer-state")
    api = KaggleApi()
    api.authenticate()
    while not dataset_ready(api,ref,folder):
        time.sleep(60)
    manifest = folder/("fdx-"+kind+".json")
    with TemporaryDirectory(dir=WORK) as tmp:
        api.dataset_download_file(ref+"/1",manifest.name,tmp,quiet=True,force=True)
        if (Path(tmp)/manifest.name).read_bytes() != manifest.read_bytes():
            raise ValueError(f"Remote {kind} manifest differs from the staged arrays")
    record = json.loads(manifest.read_text())
    check = WORK/"verified-preparation"/(kind+"-dataset.json")
    check.parent.mkdir(parents=True,exist_ok=True)
    write_json(check,dict(ref=ref+"/1",private=True,manifest_sha256=digest(manifest),
                          files=len(record["files"]),arrays_bytes=record["total_bytes"]))
    print(f"Verified private {ref}/1 and its downloaded manifest",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("checkpoint", "corpus", "context", "finetune-static"))
    p.add_argument("output", type=Path)
    p.add_argument("dataset")
    p.add_argument("--pinned-checkpoint", type=Path)
    p.add_argument("--transfer-arrays", action="store_true")
    args = p.parse_args()
    if args.kind == "checkpoint" and args.pinned_checkpoint is None:
        p.error("checkpoint requires --pinned-checkpoint")
    if args.transfer_arrays and args.kind not in ("context","finetune-static"):
        p.error("--transfer-arrays applies to context or finetune-static")
    stage(args.kind, args.output, args.dataset, args.pinned_checkpoint)
    if args.transfer_arrays:
        transfer_arrays(args.kind,args.output,args.dataset)
