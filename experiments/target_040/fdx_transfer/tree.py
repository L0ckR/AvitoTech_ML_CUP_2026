"""Measure FDX features in the existing LambdaMART ensemble with its matched control."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numba as nb
import numpy as np
import polars as pl
from avito_ranker.data import flatten

from evaluate import write_submission
from neural_prepare import write_json
from .. import validation
from ..fdx16p20.configure import CACHE, RUN as FDX_RUN
from ..full_graph import folds, pool, segments, slate_mixture, tree_mixture as parent
from ..promotion import composition
from ..swing.measure import ndcg
from ..trajectory import adapter as trajectory
from ..warm_adaptation.run import within_feed


MIXTURE_NAME = "temporal-mixture-544-finetune-512-expanded-student512-1621-finetune-64-expanded"
FULL_GRAPH = Path(parent.__file__).parent
GATE = FULL_GRAPH / f"{MIXTURE_NAME}.json"
CONTROL = FULL_GRAPH / f"tree-{MIXTURE_NAME}-target-mix.json"
OOF_CONTROL = CACHE / "tree-mixture-544-graph-student64-target-mix" / "recipe.json"
ARM_NAMES = ("control", "fdx_context", "fdx_trajectory", "fdx_logits")
STATIC = ("xp_imp_c50", "seq_max_all", "seq_top3", "seq_argmax_hpos")
COMPETITION = ("ctx_hs_mutual", "ctx_hn_e1_rrw", "ctx_hn_bestrk")
JACCARD = ("history_anchor_jaccard_mean", "history_anchor_jaccard_max", "history_anchor_covered")


@nb.njit(cache=True, inline="always")
def bit_count(bits):
    count = 0
    while bits:
        bits &= bits - np.uint64(1)
        count += 1
    return count


@nb.njit(cache=True, parallel=True, fastmath=True)
def anchor_overlap(candidate_offsets, sizes, history_offsets, lengths, candidates, history, bank):
    """For each candidate compare its top eight recent semantic matches to the other candidates' matches."""
    result = np.zeros((len(candidates), 3), dtype=np.float32)
    dims = bank.shape[1]
    for feed in nb.prange(len(sizes)):
        anchors = np.empty((32, dims), dtype=np.float32)
        unique = np.empty(32, dtype=np.int64)
        count = 0
        start = candidate_offsets[feed]
        for event in range(min(32, lengths[feed])):
            item = history[history_offsets[feed] + event]
            if item < 0 or np.any(unique[:count] == item):
                continue
            vector = bank[item].astype(np.float32)
            norm = np.sqrt((vector * vector).sum())
            if norm > 0:
                anchors[count] = vector / norm
                unique[count] = item
                count += 1
        if not count:
            continue
        masks = np.zeros(sizes[feed], dtype=np.uint64)
        for i in range(len(masks)):
            item = candidates[start + i]
            if item < 0:
                continue
            vector = bank[item].astype(np.float32)
            top = np.zeros(8, dtype=np.float32)
            keys = np.full(8, -1, dtype=np.int64)
            for k in range(count):
                similarity = (vector * anchors[k]).sum()
                if similarity <= top[-1]:
                    continue
                rank = 7
                while rank and similarity > top[rank - 1]:
                    top[rank], keys[rank] = top[rank - 1], keys[rank - 1]
                    rank -= 1
                top[rank], keys[rank] = similarity, k
            for k in keys:
                if k >= 0:
                    masks[i] |= np.uint64(1) << np.uint64(k)
            result[start + i, 2] = bit_count(masks[i]) / min(count, 8)
        for i in range(len(masks)):
            if not masks[i]:
                continue
            total, largest, others = 0.0, 0.0, 0
            for j in range(len(masks)):
                if i == j or not masks[j]:
                    continue
                similarity = bit_count(masks[i] & masks[j]) / bit_count(masks[i] | masks[j])
                total += similarity
                largest = max(largest, similarity)
                others += 1
            if others:
                result[start + i, 0] = total / others
                result[start + i, 1] = largest
    return result


def exact_features(keys, source):
    if source.height != keys.height:
        raise ValueError("Incomplete feature keys")
    aligned = keys.join(source, on=pool.KEYS, how="left", validate="1:1", maintain_order="left")
    if aligned.null_count().to_numpy().any():
        raise ValueError("Feature keys do not cover the parent")
    return aligned.drop(pool.KEYS)


def fdx_logits(args, split, flat, keys):
    pilot_file = args.pilot / f"fdx-{split}.npy"
    pilot = np.load(pilot_file, mmap_mode="r", allow_pickle=False)
    if pilot.shape != (len(flat),) or not np.isfinite(pilot).all():
        raise ValueError("Invalid train-only FDX forecasts")
    features = exact_features(keys, flat.with_columns(pl.Series("fdx_train_only_logit", pilot)))
    sizes = keys.group_by("feed_id", maintain_order=True).len()["len"].to_numpy()
    offsets = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
    return features.with_columns(
        pl.Series("fdx_train_only_z", within_feed(features["fdx_train_only_logit"].to_numpy(), offsets))
    ), pool.digest(pilot_file)


def extra_features(args, split, frame, base, names):
    feed = flatten.read_feeds(split)
    layout = flatten.feed_layout(feed)
    item_ids = flatten.read_flat(split, "cand_item_id")
    flat = pl.DataFrame({"feed_id": np.repeat(feed["feed_id"].to_numpy(), layout[1]), "item_id": item_ids})
    keys = frame.select(pool.KEYS)
    pilot_features, pilot_sha = fdx_logits(args, split, flat, keys)
    if args.logits_only:
        matrix = np.column_stack((base, pilot_features.to_numpy())).astype(np.float32, copy=False)
        widths = {"control": len(names), "fdx_logits": len(names) + pilot_features.width}
        return matrix, [*names, *pilot_features.columns], widths, {"fdx_scores_sha256": pilot_sha}
    static_paths = {name: FDX_RUN / "artifacts/feature_cache" / split / f"{name}.npy" for name in STATIC}
    static = [np.load(file, mmap_mode="r", allow_pickle=False) for file in static_paths.values()]
    overlap = anchor_overlap(*layout, flatten.read_flat(split, "cand_emb_idx"),
                             flatten.read_flat(split, "hist_emb_idx"), flatten.read_item_embeddings(split))
    context = exact_features(keys, flat.with_columns(
        *[pl.Series(name, value) for name, value in zip(STATIC, static, strict=True)],
        *[pl.Series(name, overlap[:, j]) for j, name in enumerate(JACCARD)],
    ))
    competition = keys.with_columns(
        *[pl.Series(name, base[:, names.index(name)]) for name in COMPETITION],
    ).select(
        *[(pl.col(name).rank("average").over("feed_id") / pl.len().over("feed_id"))
          .cast(pl.Float32).alias(f"{name}_relative_rank") for name in COMPETITION],
        *[(pl.col(name) - pl.col(name).max().over("feed_id")).alias(f"{name}_relative_gap") for name in COMPETITION],
    )
    static = context.hstack(competition)
    encoded, model_sha = trajectory.read(args.trajectory, split)
    encoded = exact_features(keys, encoded)
    blocks = [static, encoded, pilot_features]
    widths = dict(zip(ARM_NAMES, np.cumsum([len(names), *(block.width for block in blocks)]).tolist(), strict=True))
    all_names = [*names, *(name for block in blocks for name in block.columns)]
    matrix = np.column_stack([base, *(block.to_numpy() for block in blocks)]).astype(np.float32, copy=False)
    if np.isinf(matrix).any() or len(set(all_names)) != len(all_names):
        raise ValueError("Duplicate or infinite FDX features")
    proof = dict(static={name: pool.digest(file) for name, file in static_paths.items()},
                 trajectory_model_sha256=model_sha, trajectory_scores_sha256=pool.digest(args.trajectory / f"{split}.parquet"),
                 fdx_scores_sha256=pilot_sha)
    return matrix, all_names, widths, proof


def load_inputs(args, split):
    options = SimpleNamespace(raw=args.raw, mixture=args.mixture, target_mix=True, mean_views=False)
    return parent.inputs(options, split)


def temporal_adapter(adapters, table, offsets, fit_sha):
    values = []
    for i, (root, pred_sha, weight_sha) in enumerate(adapters):
        path = root / "held.parquet"
        training = json.loads((root / "validation.json").read_text())
        if (training["training"]["fit_feed_sha"] != fit_sha or pool.digest(path) != pred_sha
                or pool.digest(root / "adapted.pt") != weight_sha):
            raise ValueError("Temporal adapter lineage differs")
        column = f"temporal_{i}"
        table = pool.join_exact(table, path, "adapted", column)
        values.append(within_feed(table[column].to_numpy(), offsets))
    return values[0] if len(values) == 1 else within_feed(np.mean(values, axis=0), offsets)


def train_residual(args, x, names, count, y, sizes, initial, use, mass, predict):
    fitted = parent.fit_tree(x, y, sizes, initial, use, names[:count], args.threads, mass)
    residual = fitted.predict(x[predict, :count], raw_score=True, num_threads=args.threads)
    return (initial[predict] + parent.SHRINK * residual).astype("f4"), fitted


def chronological(args):
    control = json.loads(CONTROL.read_text())
    gate = json.loads(GATE.read_text())
    frame, experts, _, offsets, base, _, _, identity = load_inputs(args, "val")
    if gate["source_ranks"] != {k: v for k, v in identity["sources"].items() if not k.startswith("adapter")}:
        raise ValueError("Train-only forecasts differ from prior temporal run")
    start, sizes = offsets[:-1], np.diff(offsets)
    f, users, time = [frame[key].to_numpy()[start] for key in ("feed_id", "user_id", "timestamp")]
    targets = frame["target"].to_numpy()
    held = time > validation.FIT_END
    test_users = flatten.read_feeds("test")["user_id"].to_numpy()
    excluded = np.unique(np.r_[users[held], test_users])
    fit = ~held & ~np.isin(users, excluded[excluded > 0])
    fit_sha = hashlib.sha256(np.sort(f[fit]).astype("<i4").tobytes()).hexdigest()
    if fit.sum() != 7492 or fit_sha != gate["train_sha"] or fit_sha != control["training_sha"]:
        raise ValueError("Temporal fit differs from prior matched control")
    held_rows = np.repeat(held, sizes)
    held_offsets = np.r_[0, np.cumsum(sizes[held])]
    held_table = frame.filter(pl.Series(held_rows))
    companion = gate["companion"]
    adapted = temporal_adapter(
        [(args.temporal_adapter, gate["temporal_held_sha"], gate["temporal_adapter_sha"]),
         (Path(companion["root"]), companion["held_sha"], companion["weights"])],
        held_table.select(pool.KEYS), held_offsets, fit_sha,
    )
    initial = (experts @ np.asarray(gate["weights"])).astype("f4")
    strata = segments.segments("val")
    if not np.array_equal(strata["feed_id"].to_numpy(), f):
        raise ValueError("The mixture density strata differ")
    masses, mass_proof = parent.importance(composition.strata(strata), np.asarray(identity["target_mix"]["test_counts"]),
                                          sizes, fit, 61019)
    matrix, names, widths, proof = extra_features(args, "val", frame, base, identity["features"])
    del base
    scores, metrics = {}, {}
    for arm, count in widths.items():
        adjusted, _ = train_residual(args, matrix, names, count, targets, sizes, initial, fit, masses["context"], held_rows)
        scores[arm] = (0.5 * (adapted + within_feed(adjusted, held_offsets))).astype("f4")
        metrics[arm] = ndcg(held_table["feed_id"].to_numpy(), targets[held_rows], scores[arm])
        print(arm, float(metrics[arm][time[held] <= validation.TUNE_END].mean()), flush=True)
    early = time[held] <= validation.TUNE_END
    chosen = args.arm or max(widths, key=lambda arm: (round(float(metrics[arm][early].mean()), 12), -ARM_NAMES.index(arm)))
    waves = {}
    for wave, mask in (("early", early), ("late", ~early), ("both", np.ones(int(held.sum()), dtype=bool))):
        values = {arm: float(metric[mask].mean()) for arm, metric in metrics.items()}
        np.testing.assert_allclose(values["control"], control["waves"][wave]["ndcg"]["context"], atol=1e-10, rtol=0)
        waves[wave] = dict(feeds=int(mask.sum()), ndcg=values, paired={
            arm: pool.pair(metrics[arm][mask], metrics["control"][mask], users[held][mask], f[held][mask])
            for arm in widths if arm != "control"
        })
    output = args.run / "tree-temporal-val.parquet"
    folds.save_frame(held_table.select(pool.KEYS).with_columns(
        *[pl.Series(arm, score) for arm, score in scores.items()], pl.Series("score", scores[chosen]),
    ), output)
    selection = "Fixed feature arm" if args.arm else "Maximum early NDCG; prefer simpler arm on ties"
    report = dict(chosen=chosen, selection=selection, waves=waves,
                  fit_feeds=int(fit.sum()), fit_sha256=fit_sha, prior_control_sha256=pool.digest(CONTROL),
                  gate_sha256=pool.digest(GATE), score_file=str(output), val_sha256=pool.digest(output),
                  matches_prior_control=True, width=widths, feature_names=names, val_features=proof,
                  masses=mass_proof, fit_parameters=identity["parameters"], rounds=identity["rounds"],
                  shrinkage=parent.SHRINK, lightgbm=lgb.__version__)
    write_json(args.run / "tree-temporal.json", report)
    print(json.dumps({"chosen": chosen, "waves": {k: v["ndcg"] for k, v in waves.items()}}), flush=True)


def oof_test(args):
    temporal_file = args.run / "tree-temporal.json"
    temporal = json.loads(temporal_file.read_text())
    choice = temporal["chosen"]
    if pool.digest(Path(temporal["score_file"])) != temporal["val_sha256"]:
        raise ValueError("Temporal decision no longer matches the held validation file")

    reference = json.loads(OOF_CONTROL.read_text())
    expected = reference["identity"].copy()
    old_folds = expected.pop("folds")
    frame, experts, adapted, offsets, base, weights, _, identity = load_inputs(args, "val")
    if identity != expected:
        raise ValueError("Different source, adapters or feature control for OOF")
    matrix, names, widths, val_proof = extra_features(args, "val", frame, base, identity["features"])
    del base
    if names != temporal["feature_names"] or widths != temporal["width"] or val_proof != temporal["val_features"]:
        raise ValueError("The chosen temporal inputs differ from the OOF inputs")

    fold_members = Path(identity["sources"]["adapter"]["root"]) / "oof.parquet"
    table = pl.read_parquet(fold_members, columns=[*pool.KEYS, "fold"])
    if not table.select(pool.KEYS).equals(frame.select(pool.KEYS)):
        raise ValueError("The neural and tree OOF keys differ")
    start, sizes = offsets[:-1], np.diff(offsets)
    held_folds = table["fold"].to_numpy()[start]
    feed_ids, buyers, timestamps = (frame[key].to_numpy()[start] for key in ("feed_id", "user_id", "timestamp"))
    targets = frame["target"].to_numpy()
    test_buyers = flatten.read_feeds("test")["user_id"].to_numpy()
    banned = np.isin(buyers, np.unique(test_buyers[test_buyers > 0]))
    strata = segments.segments("val")
    if not np.array_equal(strata["feed_id"].to_numpy(), feed_ids):
        raise ValueError("Different OOF density strata")
    cells = composition.strata(strata)
    target_counts = np.asarray(identity["target_mix"]["test_counts"])
    result = np.full(frame.height, np.nan, dtype=np.float32)
    models, fold_proof = [], []
    count = widths[choice]
    for k, (weight, previous) in enumerate(zip(weights, old_folds, strict=True)):
        fit = (held_folds != k) & ~banned
        hold = held_folds == k
        if (previous["fold"] != k or folds.fingerprint(feed_ids[fit]) != previous["train_sha"]
                or folds.fingerprint(feed_ids[hold]) != previous["held_sha"]):
            raise ValueError("OOF buyers differ from the published control")
        prediction_rows = np.repeat(hold, sizes)
        initial = (experts @ weight).astype("f4")
        masses, _ = parent.importance(cells, target_counts, sizes, fit, 61019 + k)
        result[prediction_rows], fitted = train_residual(
            args, matrix, names, count, targets, sizes, initial, fit, masses["context"], prediction_rows,
        )
        models.append(fitted)
        path = args.run / f"tree-fold-{k}.txt"
        pending = path.with_suffix(".pending")
        fitted.save_model(str(pending))
        pending.replace(path)
        fold_proof.append({"train_sha256": previous["train_sha"], "held_sha256": previous["held_sha"],
                           "model_sha256": pool.digest(path), "train_feeds": int(fit.sum()), "held_feeds": int(hold.sum())})
        print("OOF fold", k, int(fit.sum()), int(hold.sum()), flush=True)
    if not np.isfinite(result).all():
        raise ValueError("Incomplete OOF forecast")
    values = (0.5 * (adapted + within_feed(result, offsets))).astype("f4")
    del matrix, result, experts, adapted
    old_val, old_test = (OOF_CONTROL.with_name(f"{s}.parquet") for s in ("val", "test"))
    if pool.digest(old_val) != reference["val_sha"]:
        raise ValueError("The old OOF control changed")
    baseline = pool.join_exact(frame.select(pool.KEYS), old_val, "score", "control")
    candidate_feeds = frame["feed_id"].to_numpy()
    candidate_metric, control_metric = (
        ndcg(candidate_feeds, targets, array) for array in (values, baseline["control"].to_numpy())
    )
    waves = {}
    for wave, mask in (("all", np.ones(len(start), dtype=bool)),
                       ("early", (timestamps > validation.FIT_END) & (timestamps <= validation.TUNE_END)),
                       ("late", timestamps > validation.TUNE_END)):
        expected_feeds, _ = validation.EXPECTED[wave]
        if int(mask.sum()) != expected_feeds:
            raise ValueError(f"Different {wave} OOF feeds")
        observed = float(control_metric[mask].mean())
        np.testing.assert_allclose(observed, reference["waves"][wave]["ndcg"]["context"], atol=1e-10, rtol=0)
        waves[wave] = dict(feeds=expected_feeds, ndcg={"control": observed, "selected": float(candidate_metric[mask].mean())},
                           paired=pool.pair(candidate_metric[mask], control_metric[mask], buyers[mask], feed_ids[mask]))
    val_file = args.run / "tree-oof-val.parquet"
    folds.save_frame(baseline.with_columns(pl.Series("score", values)), val_file)
    del frame, baseline, targets

    frame, experts, adapted, offsets, base, test_weights, _, identity = load_inputs(args, "test")
    if identity != expected:
        raise ValueError("Different frozen source forecasts across OOF and test")
    matrix, test_names, test_widths, test_proof = extra_features(args, "test", frame, base, identity["features"])
    del base
    if (names != test_names or widths != test_widths
            or val_proof.get("trajectory_model_sha256") != test_proof.get("trajectory_model_sha256")):
        raise ValueError("Different source columns or trajectory model on test")
    branches = []
    for fitted, weight, test_weight in zip(models, weights, test_weights, strict=True):
        np.testing.assert_array_equal(weight, test_weight)
        initial = (experts @ weight).astype("f4")
        correction = fitted.predict(matrix[:, :count], raw_score=True, num_threads=args.threads)
        branches.append(within_feed((initial + parent.SHRINK * correction).astype("f4"), offsets))
    values = (0.5 * (adapted + within_feed(np.mean(branches, axis=0), offsets))).astype("f4")
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite test scores")
    del matrix, experts, adapted
    old_test_proof = json.loads(old_test.with_suffix(".json").read_text())
    if (old_test_proof["matching_val_sha"] != reference["val_sha"] or old_test_proof["model_sha256"] != reference["model_sha"]
            or pool.digest(old_test) != old_test_proof["prediction_sha256"]):
        raise ValueError("The old test control differs from its verified OOF recipe")
    template = args.raw / "sample_submission.parquet"
    comparison = pool.join_exact(frame.select(pool.KEYS), old_test, "score", "control")
    ids, items = (frame[key].to_numpy() for key in pool.KEYS)
    ranking = [np.lexsort((items, -array, ids)) for array in (values, comparison["control"].to_numpy())]
    output = args.run / "submission-tree.parquet"
    raw_test = args.run / "tree-test-raw.parquet"
    pending = output.with_suffix(".pending")
    forecast = frame.select(pool.KEYS).with_columns(pl.Series("score", values))
    folds.save_frame(forecast, raw_test)
    write_submission(forecast, template, pending)
    submitted = pl.read_parquet(pending)
    if not submitted.select(pool.KEYS).equals(pl.read_parquet(template, columns=pool.KEYS)):
        raise ValueError("Submission order differs from the official sample")
    recovered = pool.join_exact(frame.select(pool.KEYS), pending, "score", "restored")["restored"].to_numpy()
    np.testing.assert_array_equal(values.view(np.uint32), recovered.view(np.uint32))
    pending.replace(output)
    proof = dict(chosen=choice, temporal_report_sha256=pool.digest(temporal_file), folds=fold_proof, waves=waves,
                 val_file=str(val_file), val_sha256=pool.digest(val_file), submit_file=str(output), submission_sha256=pool.digest(output),
                 test_rows=frame.height, test_feeds=len(offsets)-1, top1_changed=int((ranking[0][offsets[:-1]] != ranking[1][offsets[:-1]]).sum()),
                 raw_test_file=str(raw_test), raw_test_sha256=pool.digest(raw_test),
                 test_features=test_proof, public_ndcg=None)
    write_json(args.run / "tree-oof.json", proof)
    print({"submission": str(output), "waves": {name: v["ndcg"] for name, v in waves.items()}}, flush=True)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("chronological", "oof-test"))
    parser.add_argument("--arm", choices=ARM_NAMES, help="Preselect a fixed feature set for the temporal experiment")
    parser.add_argument("--logits-only", action="store_true", help="Add only the raw and normalized train-only FDX logits")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--raw", type=Path, default=CACHE / "raw/competition")
    parser.add_argument("--mixture", type=Path, default=CACHE / "slate-mixture-544-graph-student64")
    parser.add_argument("--temporal-adapter", type=Path, default=slate_mixture.GRAPH / "finetune-512-expanded")
    parser.add_argument("--trajectory", type=Path, default=CACHE / "trajectory/causal-65536/encoder192/step-6336")
    parser.add_argument("--pilot", type=Path, default=CACHE / "fdx-pilot-dec02")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    root = CACHE / "fdx-transfer-dec02"
    args.run = args.run or root / ("logits-only" if args.logits_only else "tree")
    if args.logits_only:
        if args.arm not in (None, "control", "fdx_logits"):
            parser.error("--logits-only supports the control and fdx_logits arms")
        if args.run.resolve() in (root / "tree", root / "public"):
            parser.error("Use a separate output directory for --logits-only")
    args.run.mkdir(parents=True, exist_ok=True)
    nb.set_num_threads(args.threads)
    if args.action == "chronological":
        chronological(args)
    else:
        oof_test(args)


if __name__ == "__main__":
    cli()
