"""Measure full-slate ranking after continuation on ground truth, real soft targets and the placebo."""
import json
import numpy as np
import polars as pl
import torch

from . import fit
from ... import evaluate as ev, seed_pool, train
from ...collab_input import continue_graph as graph
from ...grouped_adaptation.run import save_scores
from ...weight_average import after_fullft, collect, evaluate as study, forecast


def predict(split, arms, trained):
    keys, off = seed_pool.canonical(split)
    root = fit.WORK / "production"
    scores_path = root / f"scores-{split}.parquet"
    marker = scores_path.with_suffix(".json")
    if trained["index"] != fit.END or trained["recipe"] != ev.sha(root/"recipe.json"):
        raise ValueError("Incomplete student training")
    origins = {}
    models = {}
    for name in arms:
        file = root / name / "resume.pt"
        digest = ev.sha(file)
        state = torch.load(file, map_location="cpu", weights_only=True)
        if (digest != trained["members"][name] or state["index"] != fit.END or
                state["recipe"]["seed"] != 42 or
                [r["part"] for r in state["records"][-(fit.END-fit.START):]] != graph.schedule()[fit.START:fit.END].tolist()):
            raise ValueError("Student weights or train feeds differ")
        model, _ = graph.load_source_graph(42, 512, "cpu")
        model.load_state_dict(state["model"], strict=True)
        models[name] = model.eval()
        origins[name] = digest
    if not marker.exists():
        rng = np.random.default_rng(99)
        bank = train.get_bank(split, "mmap", "cpu")
        pieces = [forecast.predict_shard(split, part, models, bank, rng) for part in train.parts(split)]
        frame = pl.concat(pieces).sort(ev.KEY)
        if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
            raise ValueError("Inference missed original candidates")
        save_scores(frame, scores_path)
        ev.write_report(marker, dict(weights=origins, sha=ev.sha(scores_path)))
    if json.loads(marker.read_text()) != dict(weights=origins, sha=ev.sha(scores_path)):
        raise ValueError("Existing predictions were built from different checkpoints")
    frame = pl.read_parquet(scores_path)
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("Forecast keys changed")
    return keys, off, {k:frame[k].to_numpy() for k in arms}, ev.sha(scores_path)


def combined(split, keys, off, scores, card):
    path = forecast.forecast_path(split, 512)
    expected = card["validation_sha" if split == "val" else "test_forecast_sha"]
    if ev.sha(path) != expected or card["release"]["sha256"] != fit.ISSUED:
        raise ValueError("Source SWA forecasts differ from the released reference")
    frame = pl.read_parquet(path)
    if not frame.select(ev.KEY).cast(keys.schema).equals(keys):
        raise ValueError("SWA and students score different menus")
    reference = frame["mean42"].to_numpy()
    unchanged = frame["mean666"].to_numpy()
    return {name:study.raw_model({"mean42": raw, "mean666": unchanged}, "mean", "pool", off)
            for name,raw in {"issued":reference, **scores}.items()}


def main():
    trained = json.loads((fit.HERE/"trained.json").read_text())
    card = json.loads((collect.HERE/"progress-512.json").read_text())
    keys,off,raw,digest = predict("val",fit.ARMS,trained)
    neural = combined("val",keys,off,raw,card)
    with np.load(ev.DATA) as pack:
        data = dict(pack)
    base = ev.parent_validation(data,json.loads((ev.kernel.HERE/"submission.json").read_text()))
    mixed = {k:after_fullft.half(base,v,off) for k,v in neural.items()}
    judge = ev.official_scorer()
    full = {k:ev.assess(s, data["f"], data["i"], data["y"], judge)["summary"]["ndcg"] for k,s in raw.items()}
    waves = {}
    for wave in ("early","late"):
        rows = np.repeat(data[wave],np.diff(off))
        args = [data[k][rows] for k in ("f","i","y")]
        measures = {k:ev.assess(s[rows],*args,judge) for k,s in mixed.items()}
        values = {k:v["summary"]["ndcg"] for k,v in measures.items()}
        np.testing.assert_allclose(values["issued"], card["waves"][wave]["ndcg"]["mean"], atol=1e-12, rtol=0)
        deltas = {k:ev.compare(measures["distill"],measures[k],args[-1]) for k in ("issued","shuffled","click")}
        waves[wave] = dict(ndcg=values, distill_vs=deltas)
    ok = all(v["delta"]>0 for w in waves.values() for v in w["distill_vs"].values())
    report = dict(train=trained, validation_forecast_sha=digest, full_standalone=full,
                  reference_sha=fit.ISSUED, waves=waves, eligible=ok, public=None)
    ev.write_report(fit.HERE/"validation.json", report)
    print(full, {w:v["ndcg"] for w,v in waves.items()}, flush=True)
    if ok:
        keys,off,raw,digest = predict("test",("distill",),trained)
        neural = combined("test",keys,off,raw,card)["distill"]
        scores = fit.WORK/"student-and-mean666-test.parquet"
        save_scores(keys.with_columns(pl.Series("score",neural)),scores)
        release = ev.build_test(scores,fit.HERE/"submission-graph512-distilled-528.parquet",.5)
        ev.write_report(fit.HERE/"submission.json",dict(**release, test_forecast_sha=digest,
                        validation_sha=ev.sha(fit.HERE/"validation.json")))


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    main()
