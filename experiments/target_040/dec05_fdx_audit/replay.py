"""Measure the information lost when one exposure count stands in for eight inputs of a frozen FDX."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds, rows_of_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.features.names import ENCODER_INPUTS
from avito_ranker.features.store import load_input
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Checkpoint, RankerConfig, build_ranker, load_recipe
from avito_ranker.training.optim import Schedule
from avito_ranker.training.train import TrainingRecipe

from ..dec04_ensemble.mixer import C, layout
from ..dec04_neural.density import HOST
from ..dec04_stack.scores import official_report
from ..dec04_terminal.teacher import normalize
from ..fdx_pilot import blend, verify

OUT = HOST / "dec05_fdx_audit"
FULL = C / "fdx-pilot-all"
UPSTREAM = C / "reference"
EXPOSURE = "xp_imp_c50"


def optimizer_decay(recipe, original_steps, actual_steps):
    results = {}
    for name, steps in (("upstream",original_steps),("our_full",actual_steps)):
        schedule = Schedule.from_fraction(steps,recipe.learning_rate,recipe.warmup_steps,recipe.cooldown_fraction)
        lr = np.fromiter((schedule.learning_rate(i) for i in range(steps)),dtype="f8",count=steps)
        wd = recipe.weight_decay
        cumulative = np.cumsum(np.log1p(-wd*lr))
        results[name] = dict(steps=steps,weight_decay=wd,learning_rate_sum=float(lr.sum()),
                             zero_gradient_multiplier=float(np.exp(cumulative[-1])),
                             first_epoch_multiplier=float(np.exp(cumulative[steps//10-1])))
        if name == "our_full":
            lo,hi = 0.,wd
            for _ in range(32):
                mid = (lo+hi)*.5
                if np.log1p(-mid*lr).sum() < np.log(results["upstream"]["zero_gradient_multiplier"]):
                    hi = mid
                else:
                    lo = mid
            results[name]["weight_decay_matching_upstream_product"] = mid
    Path(__file__).with_name("optimizer-decay.json").write_text(json.dumps(results,indent=2)+"\n")
    return results


def exposure_counts(split, rows=None):
    raw = load_input(split, EXPOSURE)
    values = raw if rows is None else raw[rows]
    counts = np.rint(np.expm1(values)).astype("i4")
    assert counts.min() >= 0 and counts.max() <= 50
    np.testing.assert_allclose(values, np.log1p(counts), atol=1e-6, rtol=0)
    return counts


def estimate(view):
    train = read_feeds("train")
    with np.load(HOST / "dec04_shift/arms.npz") as samples:
        feeds = samples["uniform"]
    assert len(feeds) == 24576
    rows = rows_of_feeds(train["cand_off"].to_numpy()[feeds], train["M"].to_numpy()[feeds])
    count = exposure_counts("train", rows)
    n = np.bincount(count, minlength=51)
    columns = [c for c in view.columns if c.scaling == "log_count"]
    assert len(columns) == 8
    means = []
    for c in columns:
        value = c.scale(load_input("train", c.file)[rows])
        # Five pooled observations per bin damp fluctuations of the rare high counts.
        means.append((np.bincount(count, weights=value, minlength=51) + 5 * value.mean()) / (n + 5))
    return np.array(means, dtype="f2").T, dict(train_feeds=len(feeds), train_rows=len(rows),
                                              features=[c.file for c in columns], train_bins=n.tolist())


@torch.inference_mode()
def score(split, state, lookup):
    model = build_ranker(Checkpoint(RankerConfig.from_dict(state["config"]), state["model"])).eval()
    view = model.config.view
    data = load_split(split, view, "cpu", state["max_history"])
    counts = torch.from_numpy(exposure_counts(split))
    cols = [i for i, c in enumerate(view.columns) if c.scaling == "log_count"]
    assert len(cols) == 8
    output = [torch.full((data.n_candidates,), float("nan")) for _ in range(2)]
    batches = data.plan_batches(np.arange(data.n_feeds), 4096, 64)
    values = torch.from_numpy(lookup)
    for i, ids in enumerate(batches):
        b = data.gather(ids)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            raw = model(b)
            b.inputs[:, :, cols] = values[counts[b.candidate_row].long()].to(b.inputs.dtype)
            counterfactual = model(b)
        for dest, scored in zip(output, (raw, counterfactual)):
            data.scatter(dest, b, scored)
        if i % 100 == 0:
            print(split, i, "/", len(batches), flush=True)
    for name, result in zip(("control", "exposure"), output):
        assert torch.isfinite(result).all()
        dest = OUT / f"{name}-{split}.npy"
        with dest.with_suffix(".pending").open("wb") as stream:
            np.save(stream, result.numpy())
        dest.with_suffix(".pending").replace(dest)


def evaluate(audit, do_test):
    tab, off, n, group = layout("val")
    keys = np.column_stack((tab["feed_id"].to_numpy()[group], np.load(blend.FLAT / "val/cand_item_id.npy")))
    lab = verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), tab, group, keys)
    masks = {k:v for k,v in blend.wave_masks(tab).items() if k in ("early", "late", "all")}
    control, light = (np.load(OUT / f"{name}-val.npy") for name in ("control", "exposure"))
    gpu = np.load(FULL / "fdx-val.npy")
    first_teacher, second_teacher = [np.load(FULL / f"{name}-val.npy") for name in ("baseline", "teacher")]
    scores = dict(cpu_control=control, exposure_imputation=light, fixed20=.8*normalize(control,n)+.2*normalize(light,n),
                  archived_gpu=gpu, first_teacher=first_teacher, second_teacher=second_teacher,
                  mean2_teacher_logits=(first_teacher+second_teacher)*.5)
    metrics, per = {}, {}
    for key, value in scores.items():
        metrics[key], sig = official_report(lab, value, tab, group, masks)
        per[key] = ndcg_per_feed(value, lab["target"].to_numpy(), off, n)
        for wave, mask in masks.items():
            np.testing.assert_allclose(metrics[key][wave], per[key][mask].mean(), atol=1e-10, rtol=0)
    diff = {}
    for name in ("fixed20", "exposure_imputation", "archived_gpu"):
        diff[name] = {k:blend.pair(per[name][m], per["cpu_control"][m], tab["user_id"].to_numpy()[m],
                                  tab["feed_id"].to_numpy()[m]) for k,m in masks.items()}
    select = "fixed20" if metrics["fixed20"]["early"] > metrics["cpu_control"]["early"] else "cpu_control"
    report = dict(official=sig, audit=audit, metrics=metrics, versus_cpu_control=diff,
                  select_from_fixed20_and_control_on_early=select,
                  cpu_gpu_abs_score_quantiles=np.quantile(abs(gpu-control), [0,.5,.95,.99,1]).tolist(),
                  frozen_checkpoint_sha256=blend.sha256(FULL/"fdx.pt"))
    if do_test and select == "fixed20":
        t, _, nt, tg = layout("test")
        keys = np.column_stack((t["feed_id"].to_numpy()[tg], np.load(blend.FLAT / "test/cand_item_id.npy")))
        full, light = (np.load(OUT/f"{name}-test.npy") for name in ("control", "exposure"))
        report["file"] = blend.serialize_submission(OUT/"fixed20.parquet", .8*normalize(full,nt)+.2*normalize(light,nt),
                                                    keys, blend.TEMPLATE)
    dest = Path(__file__).with_name("results.json")
    dest.write_text(json.dumps(report, indent=2)+"\n")
    print(metrics, select, flush=True)
    return select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    state = torch.load(FULL/"fdx.pt", weights_only=True, map_location="cpu")
    cfg = RankerConfig.from_dict(state["config"])
    lookup, data = estimate(cfg.view)
    recipe = TrainingRecipe.read(UPSTREAM/"configs/recipes/student_wide.toml")
    upstream = json.loads((C.parent.parent/"experiments/target_040/fdx16p20/upstream-recipe.json").read_text())
    actual = {}
    for name in ("baseline", "teacher", "fdx"):
        checkpoint = torch.load(FULL / f"{name}.pt", weights_only=True, map_location="cpu")
        actual[name] = dict(stats=checkpoint["stats"], tensor_shapes={k:list(v.shape) for k,v in checkpoint["model"].items()
                            if k in ("dense_mean","dense_mlp.0.weight","wide.weight","domain.weight")})
    strict = json.loads((HOST/"dec04_native/exam-adapted/source.json").read_text())
    published_logs = {}
    for arm, names in upstream["member_roster"].items():
        root = UPSTREAM / "lab/nn_x" / ("w5/logs" if arm == "full_view" else "abl/logs")
        for name in names:
            log = json.loads((root / (name + ".json")).read_text())
            ft = json.loads((root / (name + "_n2cpv3s3_ft.json")).read_text())
            published_logs[name] = dict(arm=arm, retained_step=log["best_step"], val_ndcg=log["val_ndcg"],
                                        final_step=log["history"][-1]["step"], ft_saved=ft["saved"],
                                        ft_ema_ndcg=ft["oof_ndcg_ema_final"])
    audit = dict(**data, full_checkpoint_run=state["run"], actual_checkpoints=actual,
                 absent_source_encoder_columns=list(ENCODER_INPUTS),
                 true_encoder_files_on_train={k:(C/f"fdx16p20/artifacts/feature_cache/train/{k}.npy").exists() for k in ENCODER_INPUTS},
                 published_full_view=load_recipe("full").n_dense, published_light_view=load_recipe("popularity_light").n_dense,
                 published_input_count=recipe.model.view.n_inputs, published_epochs=recipe.epochs,
                 published_batch=[recipe.max_candidates, recipe.max_feeds], published=upstream["author_record"],
                 standalone_strict=strict, original_trained_members=published_logs, published_logical_steps=99840,
                 optimizer_decay=optimizer_decay(recipe, published_logs[upstream["member_roster"]["full_view"][0]]["final_step"],
                                                 actual["fdx"]["stats"]["steps"]),
                 full_train_teacher_files={k:int(np.load(FULL/f"{k}-train.npy",mmap_mode="r").size)
                                           for k in ("baseline","teacher")})
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    if not all((OUT/f"{v}-val.npy").is_file() for v in ("control","exposure")):
        score("val",state,lookup)
    choice=evaluate(audit,False)
    if args.with_test and choice == "fixed20":
        if not all((OUT/f"{v}-test.npy").is_file() for v in ("control","exposure")):
            score("test",state,lookup)
        evaluate(audit,True)


if __name__ == "__main__":
    main()
