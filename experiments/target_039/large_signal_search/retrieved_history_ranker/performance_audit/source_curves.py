"""Compare complete official validation at similar fractions of a source epoch."""
import hashlib
import json
import tarfile
from pathlib import Path
from statistics import mean

from ..grouped_adaptation import upstream


HERE = Path(__file__).resolve().parent
RECIPES = {
    "adamw_cvnd": ["v9_e10","v9_e10_s61","v9_e10_s62","v9_e10_s63"],
    "muon_retrieval_cvnd_lr002": ["v13_lr2_mix1"],
    "muon_retrieval_cvnd_lr001": [f"v14_s{k}" for k in range(92,97)],
    "muon_gru_encoder": [f"v23_gru_pre2s_s{k}" for k in range(501,507)],
}
STEPS_PER_EPOCH = 9835


def compare():
    entries, sources, horizons = {}, {}, {}
    with tarfile.open(upstream.ARCHIVE) as tar:
        for family, members in RECIPES.items():
            logs = []
            checkpoints = []
            for member in members:
                rel = f"lab/nn/logs/{member}.json"
                data = tar.extractfile(f"{upstream.PREFIX}/{rel}").read()
                log = json.loads(data)
                cfg = log["args"]
                if (cfg["max_feeds"],cfg["cand_budget"],cfg["epochs"],cfg["holdout"]) != (512,32768,10.,30000):
                    raise ValueError(f"Unexpected epoch population or sampler for {member}")
                sources[member] = dict(file=rel, sha256=hashlib.sha256(data).hexdigest())
                logs.append({r["step"]:r["val_ndcg"] for r in log["history"]})
                observed = logs[-1]
                first = min(observed,key=lambda s:abs(s-STEPS_PER_EPOCH))
                final = max(observed)
                chosen = int(log["best_step"])
                if final != 10*STEPS_PER_EPOCH or chosen not in observed or cfg["select_on"] != "holdout":
                    raise ValueError(f"Incomplete training or different checkpoint selector for {member}")
                if abs(observed[chosen]-log["val_ndcg"])>1e-9:
                    raise ValueError(f"Logged export disagrees with selected checkpoint for {member}")
                checkpoints.append(dict(member=member,first_step=first,first=observed[first],last_step=final,
                                        last=observed[final],chosen_step=chosen,chosen=observed[chosen]))
            steps = list(sorted(set.intersection(*(set(s) for s in logs))))
            entries[family] = {s:[row[s] for row in logs] for s in steps}
            horizons[family] = dict(members=checkpoints,first_mean=mean(r["first"] for r in checkpoints),
                    final_mean=mean(r["last"] for r in checkpoints),chosen_mean=mean(r["chosen"] for r in checkpoints),
                    final_minus_first=mean(r["last"]-r["first"] for r in checkpoints),
                    holdout_selected_minus_first=mean(r["chosen"]-r["first"] for r in checkpoints))
    comparison = {}
    for stage in (256,384,512,1024,2048,3072,4096):
        path = HERE.parent/"weight_average"/f"standalone-{stage}.json"
        if not path.exists():
            continue
        raw = json.loads(path.read_text())
        if (raw["feeds"],raw["rows"])!=(14423,1389971):
            raise ValueError("The local metric is not the complete official validation set")
        expected_step = STEPS_PER_EPOCH*stage/512
        author = {}
        for family, curve in entries.items():
            step = min(curve,key=lambda k:abs(k-expected_step))
            vals = curve[step]
            author[family] = dict(nearest_step=step, source_epochs=step/STEPS_PER_EPOCH,
                                  single_mean=mean(vals), single_min=min(vals), single_max=max(vals))
        comparison[stage] = dict(ours_epochs=stage/512,author=author,ours=raw["ndcg"],
                                 local_sha=hashlib.sha256(path.read_bytes()).hexdigest())
    result = dict(author_commit=upstream.REVISION,author_members=RECIPES,author_logs=sources,
                  author_epoch_steps=STEPS_PER_EPOCH,comparison=comparison,within_member_horizons=horizons)
    (HERE/"source-curves.json").write_text(json.dumps(result,indent=2)+"\n")
    for n,row in comparison.items():
        print(n,row["ours"]["lastpool"],row["ours"]["meanpool"],row["author"]["muon_retrieval_cvnd_lr002"],flush=True)


if __name__=="__main__":
    compare()
