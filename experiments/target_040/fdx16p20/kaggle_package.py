"""Build private offline Kaggle scripts from the pinned release and the local reproduction code."""
import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tomllib
import zipfile

from .configure import PROJECT, REVISION, RUN, UPSTREAM


WORK = PROJECT / ".cache/target040/kaggle-fdx"
OWNER = "locker222"
CHECKPOINT = f"{OWNER}/avito-fdx-id64-step1255-20261122"
CORPUS = f"{OWNER}/avito-fdx-all-corpus-20261122"
PROXY = f"{OWNER}/avito-fdx-exploration-proxy-20261122"
ARCHIVE = f"{OWNER}/avito-full-archive-20261117/1"
TRAJECTORY = f"{OWNER}/avito-fdx-trajectory-inputs-20261122/1"
SEEDS = f"{OWNER}/avito-fdx-encoder-seeds-20261122/1"
PACKAGE = "experiments.target_040.fdx16p20"
ARCHIVED_FIT=("legacy_teacher","legacy_dump")


def bundle(stage):
    if subprocess.check_output(["git","-C",str(UPSTREAM),"rev-parse","HEAD"], text=True).strip() != REVISION:
        raise ValueError("Expected the pinned nlpwanderer release")
    sources = {f.relative_to(UPSTREAM).as_posix(): f.read_bytes() for f in (UPSTREAM/"avito_ranker").rglob("*.py")}
    sources["configs/recipes/encoder.toml"] = (UPSTREAM/"configs/recipes/encoder.toml").read_bytes()
    sources["LICENSE"] = (UPSTREAM/"LICENSE").read_bytes()
    modules = (["kaggle_exploration"] if stage == "exploration" else
               ["kaggle_encoder","encoder_memory","encoder_resume","storage","hot_arrays","packed_targets",
                "compact_content","negative_kernels"])
    if stage == "preflight":
        modules.extend(["kaggle_preflight","encoder_batch_check"])
    if stage == "restore_check":
        modules.append("kaggle_restore")
        sources["initial-id64.json"] = Path(__file__).with_name("kaggle-initial-id64.json").read_bytes()
    if stage == "encoder_specs":
        modules = ["kaggle_encoder_specs"]
        for name in ("encoder-schedules","initial-id64"):
            sources[name+".json"] = Path(__file__).with_name("kaggle-"+name+".json").read_bytes()
    if stage == "cold_encoder":
        modules.append("kaggle_cold")
    if stage in ("score_check","encoder_scores"):
        modules.extend(("kaggle_scores","encoder_scoring","kaggle_cold","kaggle_trajectory_inputs"))
        sources["initial-id64.json"] = Path(__file__).with_name("kaggle-initial-id64.json").read_bytes()
        if stage == "encoder_scores":
            sources["encoder-seeds.json"] = Path(__file__).with_name("kaggle-encoder-seeds.json").read_bytes()
            sources["scripts/03_train_encoder.py"] = (UPSTREAM/"scripts/03_train_encoder.py").read_bytes()
    if stage in ("trajectory_inputs","ranker_inputs"):
        modules = ["kaggle_trajectory_inputs","storage"]
        kind = "ranker-inputs" if stage=="ranker_inputs" else "trajectory-flat"
        sources[kind+"-signatures.json"] = Path(__file__).with_name("kaggle-"+kind+".json").read_bytes()
    if stage == "content":
        modules = ["kaggle_content","storage"]
        sources["full-content-signature.json"] = Path(__file__).with_name("compact-content-full-check.json").read_bytes()
    if stage == "no_test":
        modules = ["kaggle_no_test","storage"]
        sources["no-test-count-signatures.json"] = Path(__file__).with_name("kaggle-no-test-counts.json").read_bytes()
    if stage == "popularity":
        modules = ["kaggle_popularity","counts","covis","storage"]
        sources["trajectory-flat-signatures.json"] = Path(__file__).with_name("kaggle-trajectory-flat.json").read_bytes()
        expected = {n:json.loads((RUN/"cpu"/(n+".json")).read_text()) for n in ("exposure","counts","covisitation")}
        sources["popularity-signatures.json"] = json.dumps(expected,sort_keys=True).encode()
    if stage in ("ranker_static","ranker_block"):
        modules.extend(("kaggle_ranker_static","ranker_pack"))
        if stage=="ranker_block":
            modules.extend(("kaggle_ranker_blocks","kaggle_encoder_features"))
        for name in ("full","popularity_light"):
            file=f"configs/recipes/model_{name}.toml"
            sources[file]=(UPSTREAM/file).read_bytes()
    if stage in ("ranker_check","modern_teacher","modern_dump"):
        modules.extend(("kaggle_ranker_runtime","ranker_pack","ranker_blocks","ranker_data","ranker_resume",
                        "kaggle_encoder_layout"))
        modules.append("kaggle_ranker_check" if stage=="ranker_check" else "kaggle_modern_teacher")
        model_names={"full","popularity_light"}
        for name in ("teacher_hard_label","teacher_hard_label_popularity_light"):
            file=f"configs/recipes/{name}.toml"
            sources[file]=(UPSTREAM/file).read_bytes()
            model_names.add(tomllib.loads(sources[file].decode())["model"])
        for name in model_names:
            file=f"configs/recipes/model_{name}.toml"
            sources[file]=(UPSTREAM/file).read_bytes()
        sources["teacher-lineage.json"]=Path(__file__).with_name("teacher-student-lineage.json").read_bytes()
    if stage in ("legacy_seeds","legacy_check",*ARCHIVED_FIT):
        modules.extend(("kaggle_legacy_seeds","legacy","lineage","configure","kaggle_encoder_layout",
                        "kaggle_ranker_runtime","ranker_pack","ranker_blocks","ranker_data","ranker_resume"))
        roster_file=Path(__file__).with_name("teacher-student-lineage.json")
        sources["teacher-lineage.json"]=roster_file.read_bytes()
        roster=json.loads(sources["teacher-lineage.json"])
        items={**roster["plateau_initializers"],**roster["teachers"]}
        files=["configs/recipes/model_full.toml","lab/src/metrics.py"]
        for folder in ("lab/nn","lab/nn_x/r6"):
            files.extend(f"{folder}/{module}.py" for module in ("train","model","data","common"))
        files.extend(f"lab/nn_x/r6/{module}.py" for module in ("cd_arms","cd_arms4"))
        files.extend(item["path"] for item in items.values() if item["trainer"].startswith("lab/"))
        for name in files:
            sources[name]=(UPSTREAM/name).read_bytes()
        if stage!="legacy_seeds":
            modules.append("legacy_resume")
            name="configs/recipes/model_popularity_light.toml"
            sources[name]=(UPSTREAM/name).read_bytes()
        if stage=="legacy_check":
            modules.extend(("kaggle_legacy_check","kaggle_ranker_check"))
        if stage in ARCHIVED_FIT:
            modules.append("kaggle_legacy_teacher")
            for name in ("model","data","common"):
                file=f"lab/nn_x/w5/{name}.py"
                sources[file]=(UPSTREAM/file).read_bytes()
            file="lab/nn_x/w12/kd/dump_teacher.py"
            sources[file]=(UPSTREAM/file).read_bytes()
    if stage == "ranker_rounding":
        modules=["kaggle_ranker_rounding","storage"]
    if stage == "encoder_layout":
        modules=["kaggle_encoder_layout","storage"]
    if stage in ("encoder_features","encoder_features_check"):
        modules=["kaggle_encoder_features","storage"]
        sources["encoder-schedules.json"] = Path(__file__).with_name("kaggle-encoder-schedules.json").read_bytes()
        if stage == "encoder_features_check":
            modules.append("kaggle_encoder_features_check")
    if stage.startswith("window"):
        modules = ["kaggle_window","corpus_resume","encoder_memory","storage","packed_targets","hot_arrays","compact_content"]
        sources["window-signatures.json"] = Path(__file__).with_name("kaggle-window-signatures.json").read_bytes()
    local = [Path(__file__).with_name(name + ".py") for name in modules]
    if stage in ("exploration","trajectory_inputs","ranker_inputs","score_check","encoder_scores"):
        local.append(PROJECT/"experiments/target_040/reference_inputs/flatten.py")
    for file in local:
        relative = file.relative_to(PROJECT)
        sources[relative.as_posix()] = file.read_bytes()
        for parent in relative.parents:
            if parent != Path("."):
                sources[(parent/"__init__.py").as_posix()] = b""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in sorted(sources.items()):
            info = zipfile.ZipInfo(name)
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def cold_parts(model):
    match = re.fullmatch(r"(all|no_test|window[123])_(id64|id128_bias)",model or "")
    if match is None or model == "all_id64":
        raise ValueError(f"Invalid seed-start encoder {model}")
    return match.groups()


def archived_parents(stage,name,segment,extra):
    roster=json.loads(Path(__file__).with_name("teacher-student-lineage.json").read_text())
    record={**roster["plateau_initializers"],**roster["teachers"]}.get(name,{})
    if record.get("trainer") not in ("lab/nn/train.py","lab/nn_x/r6/train.py"):
        raise ValueError("Select a published archived teacher or plateau initializer")
    if stage=="legacy_dump" and name in roster["plateau_initializers"]:
        raise ValueError("A plateau initializer does not contribute train logits")
    receipts=[]
    ancestors=list(extra)
    def take(member,stage_marker,seq):
        slug=member.replace("_","-")
        if not ancestors or not re.fullmatch(rf"{OWNER}/avito-fdx-{slug}-s{seq}-20261123/[1-9]\d*",ancestors[0]):
            raise ValueError(f"Expected the pinned {stage_marker} artifact for {member}")
        receipts.append(WORK/ancestors.pop(0).split("/")[1]/stage_marker)
    if "initializer" in record:
        take(record["initializer"],"fdx-legacy-initializer.json",r"\d+")
    if stage=="legacy_dump":
        take(name,"fdx-legacy-teacher.json",r"\d+")
    elif segment>1:
        take(name,"fdx-legacy-progress.json",f"{segment-1:03d}")
    if ancestors or segment<1:
        raise ValueError("Unexpected archived training segment")
    return receipts


def make(stage, segment=1, parents=(), steps=0, model=None, target=None):
    if stage in ("encoder","cold_encoder") and (segment != len(parents)+1 or len(set(parents)) != len(parents)):
        raise ValueError("Include each previous encoder segment once and in order")
    if stage == "exploration":
        title = "Avito FDX Exploration 20261122"
        datasets, kernels = [PROXY + "/1"], [ARCHIVE]
    elif stage == "preflight":
        title = "Avito FDX Runtime 20261122"
        datasets, kernels = [], []
    elif stage == "restore_check":
        title = "Avito FDX Restore Checkpoint 20261122"
        datasets, kernels = [CHECKPOINT+"/1"], []
    elif stage == "score_check":
        title = "Avito FDX Score Check 20261122"
        datasets,kernels = [CHECKPOINT+"/1",CORPUS+"/1"],[TRAJECTORY]
    elif stage == "encoder_scores":
        corpus,variant = ("all","id64") if model=="all_id64" else cold_parts(model)
        model_slug = model.replace("_","-")
        pattern = re.compile(rf"{OWNER}/avito-fdx-{model_slug}-s(\d+)-20261122/[1-9]\d*")
        matches = [pattern.fullmatch(ref) for ref in parents]
        if not matches or not all(matches):
            raise ValueError("Final scores require pinned training segments of the same encoder")
        numbers = [int(m.group(1)) for m in matches]
        if (model=="all_id64" and len(parents)!=1) or (model!="all_id64" and numbers!=list(range(1,len(numbers)+1))):
            raise ValueError("The terminal model or its full sparse checkpoint lineage is required")
        title = f"Avito FDX Scores {model.replace('_',' ').title()} 20261122"
        datasets = [CORPUS+"/1"] if corpus in ("all","no_test") else []
        windows = ("window1","window2","window3") if corpus=="all" else ((corpus,) if corpus.startswith("window") else ())
        kernels = [TRAJECTORY,f"{OWNER}/avito-fdx-full-content-20261122/1",*parents]
        kernels.extend(f"{OWNER}/avito-fdx-window-{w[-1]}-inputs-20261122/1" for w in windows)
        if corpus=="no_test":
            kernels.append(f"{OWNER}/avito-fdx-no-test-counts-20261122/1")
    elif stage == "encoder_specs":
        title = "Avito FDX Encoder Seeds 20261122"
        datasets = [CORPUS+"/1"]
        kernels = [f"{OWNER}/avito-fdx-no-test-counts-20261122/1"]
        kernels.extend(f"{OWNER}/avito-fdx-window-{i}-inputs-20261122/1" for i in (1,2,3))
    elif stage == "cold_encoder":
        corpus, variant = cold_parts(model)
        title = f"Avito FDX {model.replace('_',' ').title()} S{segment:03d} 20261122"
        kernels = [SEEDS,*parents]
        datasets = [CORPUS+"/1"] if corpus in ("all","no_test") else []
        if corpus == "no_test":
            kernels.append(f"{OWNER}/avito-fdx-no-test-counts-20261122/1")
        elif corpus.startswith("window"):
            kernels.extend((f"{OWNER}/avito-fdx-window-{corpus[-1]}-inputs-20261122/1",
                            f"{OWNER}/avito-fdx-full-content-20261122/1"))
    elif stage == "trajectory_inputs":
        title = "Avito FDX Trajectory Inputs 20261122"
        datasets, kernels = [], [ARCHIVE]
    elif stage == "ranker_inputs":
        title = "Avito FDX Ranker Inputs 20261122"
        datasets, kernels = [], [ARCHIVE]
    elif stage == "content":
        title = "Avito FDX Full Content 20261122"
        datasets, kernels = [CORPUS+"/1"], [ARCHIVE,TRAJECTORY]
    elif stage == "no_test":
        title = "Avito FDX No Test Counts 20261122"
        datasets, kernels = [CORPUS+"/1"], []
    elif stage == "popularity":
        title = "Avito FDX Ranker Popularity 20261122"
        datasets, kernels = [], [TRAJECTORY]
    elif stage == "ranker_static":
        title = "Avito FDX Static Ranker Inputs 20261122"
        datasets = [f"{OWNER}/avito-fdx-feed-context-20261122/1"]
        kernels = [f"{OWNER}/avito-fdx-ranker-popularity-20261122/1"]
    elif stage=="legacy_seeds":
        title="Avito FDX Legacy Seeds 20261123"
        check=json.loads((WORK/"native-teacher-check-launch.json").read_text())
        if check["ref"]!=f"{OWNER}/avito-fdx-native-ranker-check-20261123" or check["version"]<2:
            raise ValueError("Missing verified full and popularity-light ranker control")
        datasets=[]
        kernels=[TRAJECTORY,f"{OWNER}/avito-fdx-exploration-20261122/1",f"{check['ref']}/{check['version']}"]
    elif stage == "ranker_block":
        if target not in ("early","window1","window2","window3","val","test"):
            raise ValueError("Select one official candidate block")
        if target=="early" and parents:
            raise ValueError("The early block is independent of fitted encoders")
        if target!="early" and (len(parents)!=1 or not re.fullmatch(
                rf"{OWNER}/avito-fdx-encoder-features-{target}-20261122/[1-9]\d*",parents[0])):
            raise ValueError(f"Missing final feature parent for {target}")
        title=f"Avito FDX Ranker Block {target.title()} 20261123"
        datasets=[]
        kernels=[f"{OWNER}/avito-fdx-static-ranker-inputs-20261122/1",f"{OWNER}/avito-fdx-native-ranker-inputs-20261122/1",
                 f"{OWNER}/avito-fdx-encoder-layout-20261122/1",*parents]
    elif stage in ("ranker_check","legacy_check","modern_teacher","modern_dump",*ARCHIVED_FIT):
        shared=[TRAJECTORY,f"{OWNER}/avito-fdx-ranker-inputs-20261122/1",f"{OWNER}/avito-fdx-exploration-20261122/1"]
        diagnostic=stage in ("ranker_check","legacy_check")
        block_parts=("early",) if diagnostic else ("early","window1","window2","window3","val","test")
        if diagnostic:
            title="Avito FDX Native Ranker Check 20261123" if stage=="ranker_check" else "Avito FDX Legacy Ranker Check 20261123"
            block_refs=[f"{OWNER}/avito-fdx-ranker-block-early-20261123/1"]
        else:
            roster=json.loads(Path(__file__).with_name("teacher-student-lineage.json").read_text())["teachers"]
            check=json.loads((WORK/"native-teacher-check-launch.json").read_text())
            if check["ref"]!=f"{OWNER}/avito-fdx-native-ranker-check-20261123" or check["version"]<1:
                raise ValueError("Invalid native ranker check parent")
            if stage in ARCHIVED_FIT:
                for mark,slug in (("legacy-seeds-launch.json","legacy-seeds"),("legacy-check-launch.json","legacy-ranker-check")):
                    job=json.loads((WORK/mark).read_text())
                    if job["ref"]!=f"{OWNER}/avito-fdx-{slug}-20261123" or job["version"]<1:
                        raise ValueError(f"Incorrect pinned {slug} run")
                    shared.append(f"{job['ref']}/{job['version']}")
            else:
                shared.append(f"{check['ref']}/{check['version']}")
                if model not in roster or roster[model]["trainer"]!="scripts/04_train_member.py":
                    raise ValueError("Expected a published hard-label teacher from the FDX pools")
            teacher_slug=model.replace("_","-")
            block_refs=list(parents[:len(block_parts)])
            if len(block_refs)!=len(block_parts) or any(not re.fullmatch(
                    rf"{OWNER}/avito-fdx-ranker-block-{part}-20261123/[1-9]\d*",ref)
                    for part,ref in zip(block_parts,block_refs)):
                raise ValueError("Missing one of the six verified ranker matrices")
            extra=parents[len(block_parts):]
            if stage in ARCHIVED_FIT:
                ancestors=archived_parents(stage,model,segment,extra)
                title=(f"Avito FDX {model.replace('_',' ')} S{segment:03d} 20261123" if stage=="legacy_teacher"
                       else f"Avito FDX Dump {model.replace('_',' ')} 20261123")
            elif stage=="modern_teacher":
                if segment<1 or len(extra)!=int(segment>1) or (extra and not re.fullmatch(
                        rf"{OWNER}/avito-fdx-{teacher_slug}-s{segment-1:03d}-20261123/[1-9]\d*",extra[0])):
                    raise ValueError("Expected the immediately preceding member checkpoint")
                title=f"Avito FDX {model.replace('_',' ')} S{segment:03d} 20261123"
            else:
                if len(extra)!=1 or not re.fullmatch(rf"{OWNER}/avito-fdx-{teacher_slug}-s\d+-20261123/[1-9]\d*",extra[0]):
                    raise ValueError("Expected the pinned trained teacher")
                title=f"Avito FDX Dump {model.replace('_',' ')} 20261123"
        datasets=[]
        kernels=shared+(block_refs if diagnostic else list(parents))
    elif stage == "ranker_rounding":
        title = "Avito FDX Native Ranker Inputs 20261122"
        datasets = [f"{OWNER}/avito-fdx-static-rounding-20261122/1"]
        kernels = [f"{OWNER}/avito-fdx-static-ranker-inputs-20261122/1"]
    elif stage == "encoder_layout":
        title = "Avito FDX Encoder Layout 20261122"
        datasets = []
        kernels = [TRAJECTORY, *(f"{OWNER}/avito-fdx-window-{i}-inputs-20261122/1" for i in (1,2,3))]
    elif stage in ("encoder_features","encoder_features_check"):
        layout_ref = f"{OWNER}/avito-fdx-encoder-layout-20261122/1"
        if stage == "encoder_features_check":
            title = "Avito FDX Encoder Features Check 20261122"
            parents = [f"{OWNER}/avito-fdx-score-check-20261122/1"]
        else:
            from .kaggle_encoder_features import source_plan
            title = f"Avito FDX Encoder Features {target.title()} 20261122"
            plan = source_plan(target)
            if len(parents)!=len(plan):
                raise ValueError("Missing pinned model scores or temporal feature blocks")
            family = "encoder-features" if target=="train" else "scores"
            for parent,name in zip(parents,plan,strict=True):
                slug = name.replace("_","-")
                if not re.fullmatch(rf"{OWNER}/avito-fdx-{family}-{slug}-20261122/[1-9]\d*",parent):
                    raise ValueError(f"Invalid pinned Kaggle parent {parent} for {name}")
        datasets, kernels = [], [layout_ref,*parents]
    elif stage.startswith("window"):
        title = f"Avito FDX Window {int(stage[-1])} Inputs 20261122"
        datasets, kernels = [CORPUS+"/1"], [TRAJECTORY]
    else:
        title = f"Avito FDX All ID64 S{segment:03d} 20261122"
        datasets, kernels = [CHECKPOINT + "/1", CORPUS + "/1"], list(parents)
    slug = title.lower().replace(" ","-")
    folder = WORK / slug
    folder.mkdir(parents=True,exist_ok=True)
    data = bundle(stage)
    settings = dict(OMP_NUM_THREADS="4", NUMBA_NUM_THREADS="4", POLARS_MAX_THREADS="4", OPENBLAS_NUM_THREADS="1")
    module = stage
    if stage=="legacy_seeds":
        files=[next((WORK/"trajectory-receipt").rglob("fdx-trajectory-flat.json")),
               WORK/"exploration-result/exploration-complete.json",
               WORK/"verified-preparation/ranker_check/fdx-ranker-check.json"]
        settings.update(CUDA_VISIBLE_DEVICES="0",FDX_LEGACY_PARENTS=json.dumps(
            {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    if stage in ("ranker_check","legacy_check","modern_teacher","modern_dump",*ARCHIVED_FIT):
        verified=WORK/"verified-preparation"
        markers=[next((WORK/"trajectory-receipt").rglob("fdx-trajectory-flat.json")),
                 next((verified/"ranker_inputs").rglob("fdx-ranker-inputs.json")),
                 WORK/"exploration-result/exploration-complete.json"]
        for part,ref in zip(block_parts,block_refs,strict=True):
            parent_folder=(verified/"ranker_block_early" if part=="early" else WORK/ref.split("/")[1])
            markers.append(parent_folder/"ranker-block"/("fdx-ranker-block-"+part+".json"))
        if stage=="legacy_check":
            settings["CUDA_VISIBLE_DEVICES"]="0"
        if stage in ARCHIVED_FIT:
            module="legacy_teacher"
            markers.extend((verified/"legacy_seeds/legacy-seeds/fdx-legacy-seeds.json",
                            verified/"legacy_check/fdx-legacy-check.json",*ancestors))
            settings.update(CUDA_VISIBLE_DEVICES="0",FDX_LEGACY_MEMBER=model,FDX_LEGACY_ACTION=stage,
                            FDX_REVISION=REVISION,FDX_MAX_STEPS=str(steps))
        elif not diagnostic:
            module="modern_teacher"
            markers.append(verified/"ranker_check/fdx-ranker-check.json")
            if extra:
                marker="fdx-ranker-progress.json" if stage=="modern_teacher" else "fdx-modern-teacher.json"
                markers.append(WORK/extra[0].split("/")[1]/marker)
            settings.update(FDX_MODERN_MEMBER=model,FDX_MODERN_ACTION=stage,FDX_REVISION=REVISION,
                            FDX_SEGMENT=str(segment),FDX_MAX_STEPS=str(steps))
        settings["FDX_RANKER_PARENTS"]=json.dumps({f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in markers})
    if stage=="ranker_block":
        module="ranker_blocks"
        verified=WORK/"verified-preparation"
        markers=[verified/"static_ranker/static-ranker/fdx-static-ranker.json",
                 verified/"ranker_rounding/static-rounding/fdx-static-rounding.json",
                 verified/"encoder_layout/encoder-layout/fdx-encoder-layout.json"]
        if parents:
            markers.append(WORK/parents[0].split("/")[1]/"encoder-features"/("fdx-features-"+target+".json"))
        settings.update(FDX_RANKER_PART=target,FDX_BLOCK_PARENTS=json.dumps(
            {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in markers}))
    if stage in ("encoder_features","encoder_features_check"):
        layout = WORK/"verified-preparation/encoder_layout/encoder-layout/fdx-encoder-layout.json"
        settings["FDX_LAYOUT_SHA"] = hashlib.sha256(layout.read_bytes()).hexdigest()
        if stage == "encoder_features_check":
            diagnostic = WORK/"verified-preparation/score_check/fdx-score-check.json"
            settings["FDX_CHECKPOINT_SCORE_SHA"] = hashlib.sha256(diagnostic.read_bytes()).hexdigest()
        else:
            expected = {}
            schedules = json.loads(Path(__file__).with_name("kaggle-encoder-schedules.json").read_text())
            for name,parent in zip(plan,parents,strict=True):
                local = WORK/parent.split("/")[1]
                if target=="train":
                    marker = local/"encoder-features"/("fdx-features-"+name+".json")
                else:
                    marker = local/"fdx-encoder-scores.json"
                proof = json.loads(marker.read_text())
                item = dict(sha256=hashlib.sha256(marker.read_bytes()).hexdigest(),kaggle=parent)
                if target=="train":
                    if proof["target"]!=name or proof["layout_sha256"]!=settings["FDX_LAYOUT_SHA"]:
                        raise ValueError(f"Incorrect temporal block {name}")
                else:
                    installed = json.loads((RUN/"encoder"/name/"remote-scores.json").read_text())
                    if (installed["kaggle"]!=parent or installed["model"]!=name or proof["model"]!=name
                            or installed["completion_sha256"]!=proof["completion_sha256"]
                            or installed["targets"]!=proof["targets"] or not installed["step"]==proof["step"]==
                                schedules[name.split("_id")[0]]["logical_steps"]):
                        raise ValueError(f"Missing a verified final scoring result for {name}")
                    item.update(step=proof["step"],completion_sha256=proof["completion_sha256"])
                expected[name]=item
            settings.update(FDX_FEATURE_TARGET=target,FDX_FEATURE_PARENTS=json.dumps(expected))
    if stage == "encoder_layout":
        receipts = {"trajectory-flat":next((WORK/"trajectory-receipt").rglob("fdx-trajectory-flat.json"))}
        for i in (1,2,3):
            name = f"window{i}"
            receipts[name] = WORK/"verified-preparation"/name/name/("fdx-"+name+".json")
        settings["FDX_LAYOUT_PARENTS"] = json.dumps({name:hashlib.sha256(file.read_bytes()).hexdigest()
                                                     for name,file in receipts.items()})
    if stage == "ranker_rounding":
        static = WORK/"verified-preparation/static_ranker/static-ranker/fdx-static-ranker.json"
        reference = WORK/"static-rounding-dataset/fdx-rounding-reference.json"
        settings.update(FDX_STATIC_SHA=hashlib.sha256(static.read_bytes()).hexdigest(),
                        FDX_ROUNDING_SHA=hashlib.sha256(reference.read_bytes()).hexdigest())
    if stage == "ranker_static":
        verified = WORK/"verified-preparation"
        settings["FDX_CONTEXT_SHA"] = json.loads((verified/"context-dataset.json").read_text())["manifest_sha256"]
        settings["FDX_POPULARITY_SHA"] = hashlib.sha256((verified/"popularity/popularity/fdx-popularity.json").read_bytes()).hexdigest()
    if stage == "encoder_scores":
        module = "scores"
        verified = WORK/"verified-preparation"
        def sha(file):
            return hashlib.sha256(file.read_bytes()).hexdigest()
        completion = WORK/parents[-1].split("/")[1]/"fdx-complete.json"
        done = json.loads(completion.read_text())
        schedule = json.loads(Path(__file__).with_name("kaggle-encoder-schedules.json").read_text())[corpus]
        if done["model"]!=model or not done["step"]==done["logical_steps"]==schedule["logical_steps"]:
            raise ValueError("Final scores require the full published training schedule")
        window_hashes = {w:sha(verified/w/w/f"fdx-{w}.json") for w in windows}
        settings.update(FDX_SCORE_MODEL=model,FDX_COMPLETE_SHA=sha(completion),FDX_WINDOWS=json.dumps(window_hashes),
                        FDX_TRAJECTORY_SHA=sha(next((WORK/"trajectory-receipt").rglob("fdx-trajectory-flat.json"))),
                        FDX_FULL_SHA=sha(verified/"content/full-content/fdx-full-content.json"),
                        FDX_CORPUS_SHA=sha(WORK/"corpus-dataset/fdx-corpus.json") if datasets else window_hashes[corpus])
        if corpus=="no_test":
            settings["FDX_COUNTS_SHA"] = sha(verified/"no_test/no-test-counts/fdx-no-test-counts.json")
    if stage == "score_check":
        module = "scores"
        marker = next((WORK/"trajectory-receipt").rglob("fdx-trajectory-flat.json"))
        for key,file in (("FDX_CORPUS_SHA",WORK/"corpus-dataset/fdx-corpus.json"),
                         ("FDX_BASE_SHA",WORK/"checkpoint-dataset/current.json"),("FDX_TRAJECTORY_SHA",marker)):
            settings[key] = hashlib.sha256(file.read_bytes()).hexdigest()
    if stage == "cold_encoder":
        module = "cold"
        verified = WORK/"verified-preparation"
        def sha(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()
        marker = WORK/"corpus-dataset/fdx-corpus.json" if datasets else verified/corpus/corpus/f"fdx-{corpus}.json"
        settings.update(FDX_MAX_STEPS=str(steps),FDX_SEGMENT=str(segment),FDX_CORPUS=corpus,FDX_VARIANT=variant,
                        FDX_CORPUS_SHA=sha(marker),FDX_SEEDS_SHA=sha(verified/"encoder_specs/fdx-encoder-seeds.json"))
        if corpus == "no_test":
            settings["FDX_AUX_SHA"] = sha(verified/"no_test/no-test-counts/fdx-no-test-counts.json")
        elif corpus.startswith("window"):
            settings["FDX_AUX_SHA"] = sha(verified/"content/full-content/fdx-full-content.json")
    if stage == "restore_check":
        module = "restore"
        settings["FDX_BASE_SHA"] = hashlib.sha256((WORK/"checkpoint-dataset/current.json").read_bytes()).hexdigest()
    if stage == "ranker_inputs":
        settings["FDX_INPUT_KIND"] = "ranker"
        module = "trajectory_inputs"
    if stage.startswith("window"):
        settings["FDX_WINDOW"] = stage[-1]
        module = "window"
    if stage == "encoder":
        for key, path in (("FDX_CORPUS_SHA",WORK/"corpus-dataset/fdx-corpus.json"),
                          ("FDX_BASE_SHA",WORK/"checkpoint-dataset/current.json")):
            settings[key] = hashlib.sha256(path.read_bytes()).hexdigest()
        seed = json.loads(Path(__file__).with_name("kaggle-initial-id64.json").read_text())
        settings.update(FDX_MAX_STEPS=str(steps), FDX_SEGMENT=str(segment), FDX_INITIAL_ID_SHA=seed["sha256"])
    header = (
        "import base64, hashlib, io, os, runpy, sys, tempfile, zipfile\n"
        "from pathlib import Path\n"
        f"os.environ.update({settings!r})\n"
        f"payload = base64.b85decode({base64.b85encode(data)!r})\n"
        f"if hashlib.sha256(payload).hexdigest() != '{hashlib.sha256(data).hexdigest()}':\n"
        "    raise ValueError('Packaged source checksum mismatch')\n"
        "with tempfile.TemporaryDirectory() as source:\n"
        "    with zipfile.ZipFile(io.BytesIO(payload)) as archive:\n"
        "        archive.extractall(source)\n"
        "    sys.path.insert(0, source)\n"
        "    sys.argv = [sys.argv[0]]\n"
        "    os.environ['FDX_SOURCE'] = source\n"
        "    os.environ['NUMBA_CACHE_DIR'] = str(Path(source) / 'numba-cache')\n"
        f"    runpy.run_module('{PACKAGE}.kaggle_{module}', run_name='__main__')\n"
    )
    (folder/"run.py").write_text(header)
    metadata = dict(id=f"{OWNER}/{slug}",title=title,code_file="run.py",language="python",kernel_type="script",
                    is_private=True,enable_gpu=stage in ("encoder","cold_encoder","encoder_scores","preflight","modern_teacher","modern_dump",*ARCHIVED_FIT),enable_internet=False,
                    dataset_sources=datasets,kernel_sources=kernels)
    (folder/"kernel-metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(folder, flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("exploration","encoder","cold_encoder","encoder_specs","encoder_scores","encoder_layout","encoder_features","encoder_features_check","preflight","restore_check","score_check","trajectory_inputs","ranker_inputs","ranker_static","ranker_rounding","ranker_block","ranker_check","modern_teacher","modern_dump","content","no_test","popularity",
                                         "window1","window2","window3","legacy_seeds","legacy_check",*ARCHIVED_FIT))
    parser.add_argument("--segment", type=int, default=1)
    parser.add_argument("--parent", action="append", default=[])
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--model")
    parser.add_argument("--target",choices=("train","val","test","window1","window2","window3","early"))
    args = parser.parse_args()
    make(args.stage, args.segment, args.parent, args.steps, args.model, args.target)
