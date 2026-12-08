"""Freeze the two-arm script, precomputed RQ-kmeans books and random-code distribution."""
import argparse
import base64
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = '''
import base64
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
code = Path("/tmp/avito-sid-code")
code.mkdir(exist_ok=True)
for name, contents in sources.items():
    (code/name).write_text(contents)
(code/"sid_assets.npz").write_bytes(base64.b64decode(binary_asset))
out = Path("/kaggle/working")
for name in ("protocol.json","sid_assets.json"):
    (out/name).write_text(sources[name])
(out/"source-hashes.json").write_text(json.dumps({k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()},indent=2))
os.environ.update(OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="1", OMP_NUM_THREADS="2", POLARS_MAX_THREADS="2", PYTHONPATH=str(code))
subprocess.run([sys.executable,"-u",str(code/"kaggle_job.py")],check=True)
'''


def paths():
    files={n:ROOT/n for n in ("kaggle_neural.py","neural_prepare.py","features.py","item_priors.py","neural_data.py",
                              "neural_model.py","neural_train.py","evaluate.py")}
    files.update({n:HERE/n for n in ("sid_model.py","sid_data.py","run_arm.py","assess.py","kaggle_job.py","sid_assets.json","protocol.json")})
    files.update({"pilot_stage.py":HERE.parent/"leader_pilots_20261118/kaggle_job.py",
                  "pilot_assess.py":HERE.parent/"leader_pilots_20261118/assess.py",
                  "compare.py":HERE.parent/"neural_fulltrain_20261117/compare.py",
                  "joint_analysis.py":HERE.parent/"neural_hypotheses_20261117/joint_analysis.py",
                  "quantize.py":ROOT/"research/semantic_ids_20261118/quantize.py"})
    return files


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--slug",default="avito-sid-prefix-pilot-20261118")
    args=p.parse_args()
    sources={k:f.read_text() for k,f in paths().items()}
    for name,src in sources.items():
        if name.endswith(".py"):
            compile(src,name,"exec")
    binary=base64.b64encode((HERE/"sid_assets.npz").read_bytes()).decode()
    script="sources="+repr(sources)+"\nbinary_asset="+repr(binary)+"\n"+RUN
    compile(script,"run.py","exec")
    deps=["avito-full-archive-20261117","avito-neural-full-prep-20261117",
          "avito-neural-full-seeds-r02-20261117","avito-leader-pilots-20261118"]
    meta={"id":f"locker222/{args.slug}","title":args.slug.replace("-"," ").title(),
          "code_file":"run.py","language":"python","kernel_type":"script","is_private":True,
          "enable_internet":False,"enable_gpu":True,"dataset_sources":[],"competition_sources":[],
          "kernel_sources":[f"locker222/{n}/1" for n in deps]}
    args.directory.mkdir(exist_ok=True,parents=True)
    (args.directory/"run.py").write_text(script)
    (args.directory/"kernel-metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps({"id":meta["id"],"script_sha256":hashlib.sha256(script.encode()).hexdigest()}))


if __name__=="__main__":
    main()
