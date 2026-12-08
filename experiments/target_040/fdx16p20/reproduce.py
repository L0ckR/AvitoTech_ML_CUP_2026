"""Run the released FDX16P20:ps dependencies in order and retain independently verified stage outputs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from avito_ranker.ensemble.config import SCORED_SPLITS, load_ensemble_config, member_file
from avito_ranker.features.trajectory_encoder import files
from avito_ranker.paths import path
from .configure import RUN, UPSTREAM, REVISION
from .lineage import catalog
from .hot_arrays import release
from .storage import digest


PACKAGE="experiments.target_040.fdx16p20."
SIZES={"val":1389971,"test":2904806,"train":246745836}


def python(*args):
    subprocess.run([sys.executable,"-u",*map(str,args)],check=True)


def module(name,*args):
    python("-m",PACKAGE+name,*args)


def stage(name,operation,outputs):
    """Adopt or create complete outputs only under this reproduction's private directories."""
    folder=RUN/"stages"
    folder.mkdir(exist_ok=True)
    proof=folder/(name+".json")
    if proof.exists():
        expected=json.loads(proof.read_text())
        if expected["revision"]!=REVISION or {str(f):digest(f) for f in outputs}!=expected["files"]:
            raise ValueError(f"Changed reproduction stage {name}")
        return
    if not all(f.is_file() for f in outputs):
        operation()
    record=dict(revision=REVISION,files={})
    for f,split in outputs.items():
        if split:
            v=np.load(f,mmap_mode="r")
            if v.shape!=(SIZES[split],) or v.dtype!=np.float32 or any(
                not np.isfinite(v[lo:lo+1_000_000]).all() for lo in range(0,len(v),1_000_000)):
                raise ValueError(f"Invalid {split} scores {f}")
        elif f.stat().st_size==0:
            raise ValueError(f"Empty model {f}")
        record["files"][str(f)]=digest(f)
    pending=proof.with_suffix(".pending")
    pending.write_text(json.dumps(record,indent=2)+"\n")
    pending.replace(proof)
    print("verified",name,flush=True)


def wait_for(*paths):
    while not all(p.exists() for p in paths):
        time.sleep(15)


def encoders():
    source=Path(__file__).resolve().parent
    for corpus in ("all","no_test","window1","window2","window3"):
        if corpus.startswith("window"):
            wait_for(source/("corpus-"+corpus+"-check.json"))
        table="partial" if corpus in ("all","no_test") else "full"
        module("compact_content",table)
        release(files.content_files(table)[0])
        module("packed_targets",corpus)
        folder=files.corpus_dir(corpus)
        for k in ("tgt_new","tgt_fe_multi"):
            release(folder/(k+".npy"))
        for variant in files.VARIANTS:
            name=corpus+"_"+variant
            hosted=RUN/"encoder"/name/"remote-scores.json"
            if hosted.is_file():
                from .kaggle_score_campaign import install
                from .kaggle_package import WORK
                ref=json.loads(hosted.read_text())["kaggle"]
                install(name,ref,WORK/ref.split("/")[1])
                continue
            delay=20
            while True:
                try:
                    module("encoder","train",name)
                    break
                except subprocess.CalledProcessError as error:
                    if error.returncode==75:
                        delay=20
                        continue
                    if error.returncode!=76:
                        raise
                    print(f"{time.strftime('%Y-%m-%d %H:%M:%S %z')} retrying {name} from its saved checkpoint in {delay}s",flush=True)
                    time.sleep(delay)
                    delay=min(300,delay*2)
            wait_for(files.content_files("full")[1],*(files.corpus_dir("window"+str(i))/"window_feeds.npy" for i in files.WINDOWS))
            module("encoder","score",name)
        if corpus!="all":
            for k in ("tok_item","tok_et","tok_es"):
                release(folder/(k+".npy"))
        if corpus=="no_test":
            release(files.content_files("partial")[0])


def rankers():
    roster=catalog()
    config=load_ensemble_config(UPSTREAM/"configs/ensembles/fdx16p20_ps.toml")
    tree=RUN/"legacy-tree"
    runs=path("outputs.runs")
    def source(m,record):
        trainer=record.get("trainer","")
        if record.get("kind")=="full_view":
            return tree/"nn_x/w5/ckpt",tree/"nn_x/w5/preds"
        if trainer.startswith("lab/"):
            base=tree/("nn_x/r6" if "/r6/" in trainer else "nn")
            return base/"ckpt",base/"preds"
        return runs/"checkpoints",runs/"predictions"
    for m,record in roster["plateau_initializers"].items():
        snapshot=tree/"nn/ckpt"/f"{m}@{record['required_step']}.pt"
        stage("initializer-"+m,lambda:module("members","train",m),{snapshot:None})
    for m,record in roster["teachers"].items():
        checkpoint,pred=source(m,record)
        stage("train-"+m,lambda:module("members","train",m),{checkpoint/(m+".pt"):None})
        train_score=RUN/"member-train-scores"/(m+".npy")
        stage("score-"+m,lambda:module("members","teacher-scores",m),{train_score:"train"})
    for pool in ("mean11","mean25"):
        stage(pool,lambda:module("members","average",pool),{path("teachers."+pool):"train"})
    for m,record in roster["students"].items():
        directory,pred=source(m,record)
        checkpoint=directory/(m+".pt")
        outputs={member_file(config,m,"train_only",s,pred):s for s in SCORED_SPLITS}
        stage("train-"+m,lambda:module("members","train",m),{checkpoint:None,**outputs})
        def finetune():
            if record["kind"]=="full_view":
                module("legacy","finetune",m)
            else:
                python(UPSTREAM/"scripts/07_finetune.py","--checkpoint",checkpoint,"--member",m)
        stage("finetune-"+m,finetune,{member_file(config,m,"finetuned",s,pred):s for s in SCORED_SPLITS})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--background",action="store_true",help="Keep a local log and continue when an existing run releases the GPU pipeline.")
    background=parser.parse_args().background
    if background:
        with (RUN/"background.log").open("a") as log:
            os.dup2(log.fileno(),1)
            os.dup2(log.fileno(),2)
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S %z')} background worker {os.getpid()} ready",flush=True)
    with (RUN/"reproduce.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX if background else fcntl.LOCK_EX|fcntl.LOCK_NB)
        if background:
            if Path(__file__).with_name("result").joinpath("metrics.json").is_file():
                sys.exit(0)
            print("Continuing the standalone reproduction",flush=True)
        encoders()
        module("cpu_features","counts","covisitation","exploration","exposure","context","encoder","extras","--threads","6")
        module("ranker_pack","verify")
        rankers()
        if not Path(__file__).with_name("result").joinpath("metrics.json").is_file():
            module("finalize")
