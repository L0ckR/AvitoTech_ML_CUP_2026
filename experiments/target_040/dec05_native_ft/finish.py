"""Forward selection, one fine-tune per buyer fold and matched-device test predictions."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Ranker

from ..dec04_ensemble.mixer import layout
from ..dec04_stack.scores import official_report
from ..dec04_terminal.teacher import normalize
from ..dec05_e125_packed.panel import json_out
from ..fdx_pilot import blend, verify
from ..fdx_pilot.train import write_array
from .run import ARMS, HOST, SEED, fit_split, load_eval, plans, score

ANCHOR = HOST / "dec04_native/panel-density160/covis/comparison"
PREFIX = "strict_gradient"
W = (0.0, 0.0625, 0.125, 0.25, 0.5, 0.75, 1.0)
PARENT_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
RULES = [("direct", 0.0)] + [
    (mode, w) for mode in ("direct", "increment") for w in W[1:]
]


def net(c, file=None):
    m = Ranker(c["cfg"]).to(c["dev"])
    if file is None:
        m.load_state_dict(c["pack"]["model"])
    else:
        blob = torch.load(file, map_location="cpu", weights_only=True, mmap=True)
        m.load_state_dict(blob["state"])
        m.inference_domain = blob["inference_domain"]
        assert m.inference_domain == 2
    return m


def mixed(a, z, prev, rule):
    mode, w = rule
    if w == 0:
        return a
    return (1 - w) * a + w * z if mode == "direct" else a + w * (z - prev)


def parameter_changes(c):
    state = c["pack"]["model"]
    summary = {}
    for arm in ARMS:
        fitted = torch.load(
            c["out"] / "forward" / f"{arm}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )["state"]
        by_block = {}
        for prefix in (
            "history_encoder.",
            "cross_blocks.",
            "set_blocks.",
            "dense_mlp.",
            "head.",
            "wide.",
            "position_head.",
        ):
            delta2 = base2 = 0.0
            count = 0
            for name, old in state.items():
                if name.startswith(prefix):
                    base2 += old.double().square().sum().item()
                    delta2 += (fitted[name] - old).double().square().sum().item()
                    count += old.numel()
            by_block[prefix.rstrip(".")] = {
                "parameters": count,
                "relative_l2": float(np.sqrt(delta2 / max(base2, 1.0e-12))),
            }
        summary[arm] = by_block
    return summary


def supervised_parent_overlap(c):
    if c["tag"] == "uniform":
        with np.load(HOST / "dec04_native/panel-density160.npz") as data:
            ids = data["roster"][data["uniform"]]
    else:
        ids = np.load(HOST / "dec04_native/distilled/source-fidx.npy")
    users = c["train"]["user_id"].to_numpy()[ids]
    exclude = np.unique(
        np.r_[c["vt"]["user_id"].to_numpy(), c["test"]["user_id"].to_numpy()]
    )
    overlap = np.isin(users, exclude[exclude > 0])
    return {"feeds": len(ids), "feeds_with_known_eval_buyer": int(overlap.sum())}


def loss_mass(c):
    val = c["vt"]
    source = c["source"]
    srcn = c["train"]["M"].to_numpy()[source]
    srcoff = c["train"]["cand_off"].to_numpy()[source]
    ys = np.load(blend.FLAT / "train/cand_target.npy", mmap_mode="r")
    yc = np.array([ys[i : i + m].sum() for i, m in zip(srcoff, srcn, strict=True)])
    y = np.load(blend.FLAT / "val/cand_target.npy", mmap_mode="r")
    vc = np.add.reduceat(y, val["cand_off"].to_numpy())
    prefix, tail = plans(val["M"].to_numpy(), srcn, c["groups"], c["ids"], SEED)
    stats = {}
    for arm in ARMS:
        primary = np.concatenate([vc[i] for i in prefix])
        extra, common = [], [primary]
        for batch in tail:
            src, i = batch[arm]
            if batch["random"][0] == "source":
                extra.append(vc[i] if src == "val" else yc[i])
            else:
                common.append(vc[i])
        stats[arm] = {
            group: {
                "feeds": len(counts),
                "feeds_with_targets": int((counts > 0).sum()),
                "clicked_candidates": int(counts.sum()),
                "summed_ce_weight": float((counts > 0).sum() / 64),
            }
            for group, counts in (
                ("core_validation", np.concatenate(common)),
                ("extra", np.concatenate(extra)),
            )
        }
    return stats


def propose(c):
    out = c["out"]
    meta, off, n, g = layout("val")
    users = meta["user_id"].to_numpy()
    f = meta["feed_id"].to_numpy()
    keys = np.column_stack([f[g], np.load(blend.FLAT / "val/cand_item_id.npy")])
    lab = verify.validation_frame(
        SimpleNamespace(flat=blend.FLAT, raw=blend.TEMPLATE.parent), meta, g, keys
    )
    y = lab["target"].to_numpy()
    early, late = c["waves"]["early"], c["waves"]["late"]
    eligible = (
        early & c["clean"] & ~np.isin(users, np.unique(users[late & (users > 0)]))
    )
    assert eligible.sum() == 2052
    held = np.flatnonzero(early | late)
    assert not np.intersect1d(
        users[c["ids"]][users[c["ids"]] > 0], users[held][users[held] > 0]
    ).size
    scoped = eligible[g]
    ne = n[eligible]
    oe = ne.cumsum() - ne
    scorelist = {}
    per_early = {}
    folder = out / "forward"
    original_threads = torch.get_num_threads()
    # The uniform forward preview scored the completed arms on one thread while the next arm trained.
    inference_threads = (
        1 if c["tag"] == "uniform" and c["dev"].type == "cpu" else original_threads
    )
    torch.set_num_threads(inference_threads)
    for arm in ("parent", *ARMS):
        path = folder / f"{arm}-val.npy"
        if not path.exists():
            model = net(c, None if arm == "parent" else folder / f"{arm}.pt")
            raw = score(model, c["val"], held)
            write_array(path, raw)
            del model
        raw = np.load(path)
        assert np.isfinite(raw).all() and not raw[~(early | late)[g]].any()
        scorelist[arm] = raw
        per_early[arm] = ndcg_per_feed(raw[scoped], y[scoped], oe, ne)
    torch.set_num_threads(original_threads)
    early_ndcg = {k: float(v.mean()) for k, v in per_early.items()}
    global_arm = max(ARMS, key=early_ndcg.get)
    folds = []
    for _, hold in c["folds"]:
        ok = ~np.isin(np.flatnonzero(eligible), hold)
        folds.append(max(ARMS, key=lambda k: per_early[k][ok].mean()))
    at = normalize(np.load(ANCHOR / f"{PREFIX}-temporal.npy"), n)
    z = {k: normalize(v, n) for k, v in scorelist.items()}
    grids = {
        arm: np.stack(
            [
                ndcg_per_feed(
                    mixed(at[scoped], z[arm][scoped], z["parent"][scoped], r),
                    y[scoped],
                    oe,
                    ne,
                )
                for r in RULES
            ]
        )
        for arm in ARMS
    }

    def rule(arm, sub):
        return RULES[int(np.argmax(grids[arm][:, sub].mean(1)))]

    fwd_rule = rule(global_arm, np.ones(int(eligible.sum()), bool))
    fold_rules = [
        rule(a, ~np.isin(np.flatnonzero(eligible), held_ids))
        for a, (_, held_ids) in zip(folds, c["folds"], strict=True)
    ]
    parents = {
        arm: np.stack(
            [
                ndcg_per_feed(
                    (1 - w) * z["parent"][scoped] + w * z[arm][scoped],
                    y[scoped],
                    oe,
                    ne,
                )
                for w in PARENT_WEIGHTS
            ]
        )
        for arm in ARMS
    }
    parent_w = PARENT_WEIGHTS[int(np.argmax(parents[global_arm].mean(1)))]
    parent_folds = [
        PARENT_WEIGHTS[
            int(np.argmax(parents[a][:, ~np.isin(np.flatnonzero(eligible), h)].mean(1)))
        ]
        for a, (_, h) in zip(folds, c["folds"], strict=True)
    ]
    decision = {
        "early_feeds": int(eligible.sum()),
        "early_ndcg": early_ndcg,
        "global_ft_arm": global_arm,
        "parent_or_model": max(early_ndcg, key=early_ndcg.get),
        "score_for_selection": "buyer-disjoint early chronological",
        "per_fold_ft_arm": folds,
        "transfer_modes": RULES,
        "transfer_global": fwd_rule,
        "transfer_folds": fold_rules,
        "parent_mix": {
            "grid": PARENT_WEIGHTS,
            "arms": {a: parents[a].mean(1).tolist() for a in ARMS},
            "forward": parent_w,
            "folds": parent_folds,
        },
        "transfer_forward_early": {
            arm: [float(k.mean()) for k in gvals] for arm, gvals in grids.items()
        },
        "anchor_files": {
            k: blend.sha256(ANCHOR / f"{PREFIX}-{k}.npy")
            for k in ("oof", "temporal", "test")
        },
    }
    json_out(out / "selection.json", decision)
    print("registered", c["tag"], decision, flush=True)
    source_scores = np.load(c["archived_val"])
    scorelist["archived_parent"] = source_scores
    scorelist["half_parent"] = 0.5 * z["parent"] + 0.5 * z[global_arm]
    scorelist["selected_parent_mix"] = (1 - parent_w) * z["parent"] + parent_w * z[
        global_arm
    ]
    metric = {}
    per = {}
    for arm, v in scorelist.items():
        metric[arm], sig = official_report(
            lab, v, meta, g, {"early": early, "late": late}
        )
        per[arm] = ndcg_per_feed(v, y, off, n)
    comparisons = {}
    for left, right in [
        ("val", "parent"),
        ("random", "parent"),
        ("ordered", "parent"),
        ("random", "val"),
        ("random", "ordered"),
        ("parent", "archived_parent"),
        ("half_parent", "parent"),
        ("selected_parent_mix", "parent"),
    ]:
        comparisons[f"{left}_vs_{right}"] = {
            k: blend.pair(per[left][m], per[right][m], users[m], f[m])
            for k, m in (
                ("selection_early", eligible),
                ("early", early),
                ("late", late),
            )
        }
    transformed = mixed(at, z[global_arm], z["parent"], fwd_rule)
    variant = ndcg_per_feed(transformed, y, off, n)
    ab = ndcg_per_feed(at, y, off, n)
    strict_metrics = {}
    for label, scores in (("parent", at), ("ft", transformed)):
        strict_metrics[label], _ = official_report(
            lab, scores, meta, g, {"early": early, "late": late}
        )
    np.testing.assert_allclose(
        [strict_metrics["parent"]["late"], strict_metrics["ft"]["late"]],
        [0.3877965496463071, variant[late].mean()],
        atol=2e-9,
        rtol=0,
    )
    # Rows used for fitting carry their pre-adaptation scores in published temporal streams.
    rows = (early | late)[g]
    forward = source_scores.copy()
    forward[rows] = scorelist[global_arm][rows]
    parent_forward = normalize(source_scores, n)
    parent_forward[rows] = scorelist["selected_parent_mix"][rows]
    strict_forward = at.copy()
    strict_forward[rows] = transformed[rows]
    write_array(out / "temporal-val.npy", forward)
    write_array(out / "parentmix-temporal-val.npy", parent_forward)
    write_array(out / "strict-temporal-val.npy", strict_forward)
    report = {
        "protocol": c["spec"],
        "forward_inference_threads": inference_threads,
        "forward_examples": loss_mass(c),
        "supervised_parent_roster": supervised_parent_overlap(c),
        "relative_parameter_changes": parameter_changes(c),
        "official": sig,
        "selection": decision,
        "temporal": metric,
        "strict_temporal": strict_metrics,
        "pairs": comparisons,
        "matched_parent_vs_archived": {
            "candidate_rows": int(rows.sum()),
            "absolute_logit_delta_quantiles": np.quantile(
                np.abs(scorelist["parent"][rows] - source_scores[rows]),
                (0.0, 0.5, 0.95, 1.0),
            ).tolist(),
            "quantiles": [0.0, 0.5, 0.95, 1.0],
        },
        "length_diagnostics": {
            wave: {
                name: {
                    "feeds": int((mask & bucket).sum()),
                    "ndcg": {
                        arm: float(per[arm][mask & bucket].mean())
                        for arm in ("parent", *ARMS)
                    },
                }
                for name, bucket in (("up_to_128", n <= 128), ("above_128", n > 128))
            }
            for wave, mask in (("early", early), ("late", late))
        },
        "strict_late": {
            "baseline": float(ab[late].mean()),
            "ndcg": float(variant[late].mean()),
            "paired": blend.pair(variant[late], ab[late], users[late], f[late]),
        },
    }
    json_out(out / "temporal-results.json", report)
    json_out(Path(__file__).with_name(c["tag"] + "-temporal.json"), report)
    return decision


def complete(c, d, *, share_cpu=False):
    out = c["out"]
    report = json.loads((out / "temporal-results.json").read_text())
    if report["protocol"]["model_sha256"] != c["spec"]["model_sha256"]:
        raise ValueError("Source weights have changed since forward selection")
    for split, expected in d["anchor_files"].items():
        if blend.sha256(ANCHOR / f"{PREFIX}-{split}.npy") != expected:
            raise ValueError(
                f"{split} anchor predictions have changed since forward selection"
            )
    meta, off, n, g = layout("val")
    f = meta["feed_id"].to_numpy()
    u = meta["user_id"].to_numpy()
    keys = np.column_stack([f[g], np.load(blend.FLAT / "val/cand_item_id.npy")])
    lab = verify.validation_frame(
        SimpleNamespace(flat=blend.FLAT, raw=blend.TEMPLATE.parent), meta, g, keys
    )
    y = lab["target"].to_numpy()
    test = None
    tt, _, nt, gt = layout("test")
    tk = np.column_stack(
        [tt["feed_id"].to_numpy()[gt], np.load(blend.FLAT / "test/cand_item_id.npy")]
    )
    total_test = np.zeros(len(tk), "f8")
    oof = np.full(len(g), np.nan, "f4")
    base_oof = oof.copy()
    for j, (train, held) in enumerate(c["folds"]):
        if (
            share_cpu
            and c["tag"] == "uniform"
            and (HOST / "dec04_native/distilled/exam-student/source.json").is_file()
            and not (out.parent / "student/temporal-results.json").exists()
        ):
            print(
                "yielding CPU at a fold boundary for student forward evaluation",
                flush=True,
            )
            return
        fit = train[c["clean"][train]]
        assert not np.intersect1d(u[fit][u[fit] > 0], u[held][u[held] > 0]).size
        arm = d["per_fold_ft_arm"][j]
        tag = f"fold{j}"
        root = out / tag
        receipt = root / "complete.json"
        ids = held
        rows = np.isin(np.arange(len(n)), ids)[g]
        if receipt.is_file():
            previous = json.loads(receipt.read_text())
            assert (
                previous["arm"] == arm
                and previous["parent_sha256"] == c["spec"]["model_sha256"]
            )
            folder = root / previous["device"]
            for name, check in previous["files"].items():
                assert blend.sha256(folder / name) == check
        else:
            fit_split(c, tag, fit, [arm])
            folder = root / c["dev"].type
            model = net(c, folder / f"{arm}.pt")
            dest = folder / "oof-held.npy"
            bp = folder / "oof-parent.npy"
            tf = folder / "test.npy"
            if not dest.exists():
                write_array(dest, score(model, c["val"], ids)[rows])
            if not bp.exists():
                write_array(bp, score(net(c), c["val"], ids)[rows])
            if not tf.exists():
                if test is None:
                    test = load_eval("test", c["base"], c["val"].device)
                write_array(tf, score(model, test))
            del model
            check = {
                "arm": arm,
                "device": c["dev"].type,
                "peak_cuda_reserved": torch.cuda.max_memory_reserved()
                if c["dev"].type == "cuda"
                else 0,
                "parent_sha256": c["spec"]["model_sha256"],
                "files": {f.name: blend.sha256(f) for f in (dest, bp, tf)},
            }
            pending = receipt.with_suffix(".pending")
            pending.write_text(json.dumps(check, indent=2) + "\n")
            pending.replace(receipt)
        oof[rows] = np.load(folder / "oof-held.npy")
        base_oof[rows] = np.load(folder / "oof-parent.npy")
        total_test += np.load(folder / "test.npy")
        print(c["tag"], tag, "complete", arm, len(fit), len(held), flush=True)
    assert np.isfinite(oof).all() and np.isfinite(base_oof).all()
    test_scores = (total_test / len(c["folds"])).astype("f4")
    write_array(out / "oof-val.npy", oof)
    write_array(out / "test.npy", test_scores)
    ao = normalize(np.load(ANCHOR / f"{PREFIX}-oof.npy"), n)
    z = normalize(oof, n)
    p = normalize(base_oof, n)
    strict = ao.copy()
    parent_mix = p.copy()
    for j, (_, held) in enumerate(c["folds"]):
        rows = np.isin(np.arange(len(n)), held)[g]
        strict[rows] = mixed(ao[rows], z[rows], p[rows], d["transfer_folds"][j])
        parent_weight = d["parent_mix"]["folds"][j]
        parent_mix[rows] = (1 - parent_weight) * p[rows] + parent_weight * z[rows]
    write_array(out / "strict-oof-val.npy", strict)
    write_array(out / "parentmix-oof-val.npy", parent_mix)
    report["oof_folds"] = []
    for j, (train, held) in enumerate(c["folds"]):
        fit = train[c["clean"][train]]
        fit_known = np.unique(u[fit][u[fit] > 0])
        held_known = np.unique(u[held][u[held] > 0])
        batch_info = json.loads((out / f"fold{j}/complete.json").read_text())
        protocol_path = out / f"fold{j}" / batch_info["device"] / "protocol.json"
        detail = json.loads(protocol_path.read_text())
        held_rows = np.isin(np.arange(len(n)), held)[g]
        nh = n[held]
        subset_ndcg = {
            label: float(
                ndcg_per_feed(
                    values[held_rows], y[held_rows], nh.cumsum() - nh, nh
                ).mean()
            )
            for label, values in (("parent", base_oof), ("ft", oof), ("strict", strict))
        }
        report["oof_folds"].append(
            {
                "fold": j,
                "arm": d["per_fold_ft_arm"][j],
                "updates": detail["steps"],
                "fit_validation_feeds": len(fit),
                "additional_feeds": detail["additional_slots"],
                "held_feeds": len(held),
                "known_held_buyers_in_fold_fit": len(
                    np.intersect1d(held_known, fit_known)
                ),
                "forward_selection_model_fit_feeds_in_this_fold": len(
                    np.intersect1d(held, c["ids"])
                ),
                "device": batch_info["device"],
                "held_ndcg": subset_ndcg,
            }
        )
    masks = {"all": np.ones_like(n, bool), **c["waves"]}
    stats = {}
    per = {}
    for k, v in (
        ("parent", base_oof),
        ("ft", oof),
        ("half_parent", 0.5 * p + 0.5 * z),
        ("selected_parent_mix", parent_mix),
        ("strict_parent", ao),
        ("strict_ft", strict),
    ):
        stats[k], _ = official_report(lab, v, meta, g, masks)
        per[k] = ndcg_per_feed(v, y, off, n)
    report["oof"] = stats
    np.testing.assert_allclose(
        stats["strict_parent"]["all"], 0.38595891473824556, atol=2e-9, rtol=0
    )
    report["oof_pairs"] = {
        f"{a}_vs_{b}": {
            w: blend.pair(per[a][m], per[b][m], u[m], f[m]) for w, m in masks.items()
        }
        for a, b in (
            ("ft", "parent"),
            ("strict_ft", "strict_parent"),
            ("half_parent", "parent"),
            ("selected_parent_mix", "parent"),
        )
    }
    report["files"] = {
        "ft": blend.serialize_submission(
            out / "submission-ft.parquet", test_scores, tk, blend.TEMPLATE
        )
    }
    mode, w = d["transfer_global"]
    test_path = out / "parent-test.npy"
    parent_weight = d["parent_mix"]["forward"]
    if not test_path.exists():
        if test is None:
            test = load_eval("test", c["base"], c["val"].device)
        write_array(test_path, score(net(c), test))
    test_parent = normalize(np.load(test_path), nt)
    test_ft = normalize(test_scores, nt)
    half = 0.5 * (test_parent + test_ft)
    report["files"]["half_parent"] = blend.serialize_submission(
        out / "submission-half-parent-ft.parquet", half, tk, blend.TEMPLATE
    )
    pt = (1 - parent_weight) * test_parent + parent_weight * test_ft
    write_array(out / "parentmix-test.npy", pt)
    if parent_weight == 0.5:
        report["files"]["parent_ft"] = report["files"]["half_parent"]
    elif 0 < parent_weight < 1:
        report["files"]["parent_ft"] = blend.serialize_submission(
            out / "submission-parent-ft.parquet", pt, tk, blend.TEMPLATE
        )
    if w:
        tb = normalize(np.load(ANCHOR / f"{PREFIX}-test.npy"), nt)
        st = mixed(tb, test_ft, test_parent, (mode, w))
        write_array(out / "strict-test.npy", st)
        report["files"]["strict"] = blend.serialize_submission(
            out / "submission-strict.parquet", st, tk, blend.TEMPLATE
        )
    json_out(out / "results.json", report)
    json_out(Path(__file__).with_name(c["tag"] + "-results.json"), report)
    print("full", c["tag"], stats, report["files"], flush=True)


def finish(c, stage):
    d = (
        propose(c)
        if stage in ("all", "temporal")
        else json.loads((c["out"] / "selection.json").read_text())
    )
    if stage != "temporal":
        share_cpu = (
            stage == "all"
            and c["dev"].type == "cpu"
            and (c["out"].parent / "coordinator-active").is_file()
        )
        if (
            share_cpu
            and c["tag"] == "student"
            and not (c["out"].parent / "uniform/results.json").is_file()
        ):
            print(
                "student temporal complete; OOF coordinator resumes both models",
                flush=True,
            )
            return
        complete(c, d, share_cpu=share_cpu)
