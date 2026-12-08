"""Make an isolated upstream FDX16P20:ps workspace from the official competition tables."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tomllib


PROJECT = Path(__file__).resolve().parents[3]
CACHE = PROJECT/".cache/target040"
UPSTREAM = CACHE/"reference"
RUN = CACHE/"fdx16p20"
REVISION = "aeb69b77d3c23fc5ce05d126a0899a65fe4e7027"


def configure(cold):
    if subprocess.check_output(["git","-C",str(UPSTREAM),"rev-parse","HEAD"],text=True).strip() != REVISION:
        raise ValueError("The upstream release differs from the recipe record")
    cold = cold.resolve()
    cold.mkdir(parents=True,exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    table = tomllib.loads((UPSTREAM/"configs/paths.toml").read_text())
    table["root"] = str(RUN)
    table["configs"] = {k:str(UPSTREAM/v) for k,v in table["configs"].items()}
    table["records"] = {k:str(UPSTREAM/v) for k,v in table["records"].items()}
    table["data"].update(competition=str(CACHE/"raw/competition"),raw=str(CACHE/"raw"),
                         flat=str(CACHE/"reference-inputs/flat"))
    sample = CACHE/"raw/competition/sample_submission.parquet"
    expected = CACHE/"raw/sample_submission.parquet"
    if not sample.is_file():
        raise FileNotFoundError(sample)
    if not expected.exists():
        expected.symlink_to(sample.relative_to(expected.parent))
    if not expected.samefile(sample):
        with sample.open("rb") as a, expected.open("rb") as b:
            if hashlib.file_digest(a,"sha256").digest() != hashlib.file_digest(b,"sha256").digest():
                raise ValueError("The two locations for the official template differ")
    for section in ("corpus","content","checkpoints"):
        table["encoder"][section] = {k:str(cold/Path(v).relative_to("artifacts/data/pretrain"))
                                     for k,v in table["encoder"][section].items()}
    lines = ["root = "+json.dumps(str(RUN))]

    def emit(section,values):
        direct = {k:v for k,v in values.items() if isinstance(v,str)}
        if direct:
            lines.extend(["","["+section+"]",*(k+" = "+json.dumps(v) for k,v in direct.items())])
        for k,v in values.items():
            if isinstance(v,dict):
                emit(section+"."+k,v)

    for name,values in table.items():
        if isinstance(values,dict):
            emit(name,values)
    dest = RUN/"paths.toml"
    data = "\n".join(lines)+"\n"
    if dest.exists() and dest.read_text()!=data:
        raise ValueError("The paths of an existing isolated run have changed")
    dest.write_text(data)
    assert tomllib.loads(dest.read_text())==table
    ensemble = UPSTREAM/"configs/ensembles/fdx16p20_ps.toml"
    recipe = tomllib.loads(ensemble.read_text())
    members = recipe["members"]
    if (len(members["full_view"]),len(members["popularity_light"]))!=(16,4):
        raise ValueError("Unexpected final member roster")
    sources = [ensemble,UPSTREAM/"lab/nn_x/w12/pseudokd/train_full_pk.py",
               UPSTREAM/"lab/nn_x/w12/pseudokd/full/lane_fps.sh",UPSTREAM/"configs/recipes/teacher_mean11.toml",
               UPSTREAM/"configs/recipes/teacher_mean25.toml",UPSTREAM/"configs/recipes/encoder.toml"]
    record = dict(upstream_commit=REVISION,files={str(f.relative_to(UPSTREAM)):hashlib.sha256(f.read_bytes()).hexdigest()
                                                  for f in sources},member_roster=members,weights=recipe["weights"],
                  author_record=recipe["record"],flat_splits={s:json.loads((CACHE/"reference-inputs/flat"/s/"complete.json").read_text())
                                                             for s in ("train","val","test")})
    (Path(__file__).with_name("upstream-recipe.json")).write_text(json.dumps(record,indent=2)+"\n")
    print(dest,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder-storage",type=Path,required=True)
    configure(parser.parse_args().encoder_storage)
