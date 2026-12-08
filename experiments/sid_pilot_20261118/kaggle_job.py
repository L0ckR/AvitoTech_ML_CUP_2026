"""Run the two SID conditions against pinned official data and previous control."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

from kaggle_neural import run_seed_jobs
from neural_prepare import write_json
from pilot_stage import SCRATCH, stage_raw

CODE = Path(__file__).resolve().parent
OUTPUT = Path("/kaggle/working")


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    archive, = Path("/kaggle/input").rglob("competition.zip")
    prior_map, = Path("/kaggle/input").rglob("prior-map.json")
    original, = Path("/kaggle/input").rglob("campaign.json")
    previous, = Path("/kaggle/input").rglob("pilot.json")
    prepared = prior_map.parent
    baseline = json.loads(previous.read_text())
    if baseline["state"]!="completed" or baseline["source_campaign_sha256"] != checksum(original):
        raise ValueError("Previous matched control must come from the same r02 campaign")
    control = previous.parent / "runs/control"
    if checksum(control/"run.json") != json.loads((previous.parent/"comparison/report.json").read_text())["inputs"]["control"]["files"]["run.json"]:
        raise ValueError("Control provenance mismatch")
    assets = CODE/"sid_assets.npz"
    if checksum(assets) != json.loads((CODE/"sid_assets.json").read_text())["asset_sha256"]:
        raise ValueError("Bundled codebook / category distribution mismatch")
    (OUTPUT/"sid_assets.npz").write_bytes(assets.read_bytes())
    report={"state":"running","asset_sha256":checksum(assets),"main_sha256":checksum(original),
            "previous_control_sha256":checksum(control/"run.json"),"phase":"staging"}
    def save():
        write_json(OUTPUT/"sid-pilot.json",report)
    save()
    try:
        devices=list(range(min(2,torch.cuda.device_count())))
        if not devices:
            raise RuntimeError("SID pilot needs CUDA")
        report["devices"]=[torch.cuda.get_device_name(d) for d in devices]
        report["audit"]=stage_raw(archive,prepared)
        report["phase"]="paired_training"
        save()
        def worker(arm,device,child):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),PYTHONPATH=str(CODE))
            args=["--original",original.parent,"--raw",SCRATCH/"train","--prepared",prepared,
                  "--assets",assets,"--output",OUTPUT/"runs"/arm,"--arm",arm]
            with (OUTPUT/f"{arm}.log").open("w") as log:
                child([sys.executable,"-u",str(CODE/"run_arm.py"),*map(str,args)],env=env,log=log,phase="training")
        run_seed_jobs(["semantic","random"],devices,worker)
        sem,random=[json.loads((OUTPUT/"runs"/a/"run.json").read_text()) for a in ("semantic","random")]
        for key in ("counts","asset_sha256","starting_sha256","parameters","randomized_final_cuda_rng"):
            if sem[key]!=random[key]:
                raise ValueError(f"Arms disagree on {key}")
        for k in ("initial_rng","final_rng"):
            if sem["production"][k]!=random["production"][k]:
                raise ValueError(f"Arms disagree on production {k}")
        report["phase"]="scoring"
        save()
        subprocess.run([sys.executable,"-u",str(CODE/"assess.py"),"--main",str(original.parent),
            "--control",str(control),"--runs",str(OUTPUT/"runs"),"--metadata",str(prepared/"val/impressions"),
            "--template",str(prepared/"sample_submission.parquet"),"--output",str(OUTPUT/"comparison")],check=True)
        report.update(state="completed",phase="completed")
        save()
    except BaseException as exc:
        report.update(state="failed",error=repr(exc))
        save()
        raise


if __name__=="__main__":
    main()
