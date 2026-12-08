"""Audit source membership, permutation invariance, pairwise ablations and submission keys."""

import json
from pathlib import Path
import numpy as np
import torch

from experiments.target_040 import validation
from experiments.target_040.dec04_ensemble.mixer import layout
from experiments.target_040.dec04_readout.ridge import (
    FLAT,
    bootstrap,
    digest,
    score,
    zscore,
)
from experiments.target_040.fdx_pilot import blend
from experiments.target_040.fdx_pilot.train import training_indices
from .evaluate import REFERENCES
from .model import EXPERTS, OUT, Experts, Panel, features


def verify_assignment():
    p = Panel("val")
    ids = np.array([161, 331, 777, 996])
    model = Experts(p.q.shape[1])
    model.load_state_dict(torch.load(OUT / "experts.pt", weights_only=True))
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261206)
    order = np.concatenate(
        [
            rng.permutation(n) + start
            for n, start in zip(p.n[ids], np.r_[0, p.n[ids].cumsum()[:-1]], strict=True)
        ]
    )

    class Rearranged:
        n = p.n

        def batch(self, which):
            pos, x, q, grp, n = p.batch(which)
            return pos[order], x[order], q, grp, n

    x = features(model, p, ids)
    shuffled = features(model, Rearranged(), ids)
    err = float(np.max(np.abs(x[order] - shuffled)))
    assert err < 2.0e-5, err
    return err


def main():
    report = json.loads((OUT / "training.json").read_text())
    report["max_permutation_error_four_slates"] = verify_assignment()
    feeds, _, n, _ = layout("val")
    testfeeds, _, nt, tg = layout("test")
    train = np.load(OUT / "train-layout.npz")
    import polars as pl

    train_feeds = pl.read_parquet(FLAT / "train/feeds.parquet", columns=["user_id"])
    roster = training_indices(len(train_feeds), 630242, 20261202)[:630241]
    assert (
        np.isin(train["fidx"], roster).all() and len(np.unique(train["fidx"])) == 32768
    )
    source_user = train_feeds["user_id"].to_numpy()[train["fidx"]]
    evaluation_user = np.r_[
        feeds["user_id"].to_numpy(), testfeeds["user_id"].to_numpy()
    ]
    assert not np.intersect1d(
        source_user[source_user > 0], evaluation_user[evaluation_user > 0]
    ).size
    report["source_train_candidate_rows"] = int(train["n"].sum())
    report["train_selection"] = (
        "32768 uniform whole feeds inside the common capped roster; no nonzero official val/test buyer overlaps"
    )
    report["order"] = (
        "reference-inputs/flat feed order and candidate order; test Parquet reindexed and checked against the sample"
    )
    report["split"] = {}
    for split, ns in [("val", n), ("test", nt)]:
        ff = np.load(OUT / f"{split}-features.npy", mmap_mode="r")
        index = np.load(OUT / f"{split}-layout.npz")
        assert np.array_equal(index["fidx"], np.arange(len(ns))) and np.array_equal(
            index["n"], ns
        )
        assert np.isfinite(ff).all()
        post = ff[:, 4 : 4 + len(EXPERTS)]
        assert np.max(np.abs(post.sum(1) - 1)) < 5e-6
        report["split"][split] = {
            "rows": len(ff),
            "feeds": len(ns),
            "assignment_argmax_share": dict(
                zip(
                    EXPERTS,
                    (
                        np.bincount(post.argmax(1), minlength=len(EXPERTS)) / len(post)
                    ).tolist(),
                    strict=True,
                )
            ),
            "mean_responsibility": dict(
                zip(EXPERTS, post.mean(0, dtype="f8").tolist(), strict=True)
            ),
            "mean_entropy": float(ff[:, 3].mean(dtype="f8")),
            "feature_sha256": digest(OUT / f"{split}-features.npy"),
        }
    y = np.load(FLAT / "val/cand_target.npy")
    u = feeds["user_id"].to_numpy()
    fi = feeds["feed_id"].to_numpy()
    t = feeds["timestamp"].to_numpy()
    windows = {
        "oof-all": np.ones(len(n), bool),
        "temporal-late": t > validation.TUNE_END,
    }
    keys = np.column_stack(
        [testfeeds["feed_id"].to_numpy()[tg], np.load(FLAT / "test/cand_item_id.npy")]
    )
    report["experiments"] = {}
    for ref, (base, src, tag) in REFERENCES.items():
        dest = OUT / ref
        data = json.loads((dest / "metrics.json").read_text())
        arm = data["selected"]["arm"]
        data["source_directory"] = str(dest)
        data["mixture_minus_matched_raw"] = {}
        for wave, mask in windows.items():
            kind = wave.split("-")[0]
            m = np.load(dest / f"mixture-{kind}-val.npy", mmap_mode="r")
            control = np.load(dest / f"raw_control-{kind}-val.npy", mmap_mode="r")
            diff = (score(n, y, m) - score(n, y, control))[mask]
            data["mixture_minus_matched_raw"][wave] = {
                "delta": float(diff.mean()),
                "ci95": bootstrap(diff, u[mask], fi[mask], 20261205),
            }
        # Match the same scalar for both source-only soft probability heads; no extra target coefficients.
        a = zscore(np.load(src / f"{tag}-val.npy"), n)
        x = np.load(OUT / "val-features.npy", mmap_mode="r")
        deltas = [zscore(a + np.clip(zscore(x[:, j], n), -4, 4), n) - a for j in (0, 1)]
        data["source_heads_equal_alpha_015"] = {}
        for wave, mask in windows.items():
            anchor = np.load(base / f"{wave.split('-')[0]}-val.npy")
            v = [score(n, y, anchor + 0.15 * delta) for delta in deltas]
            dv = (v[0] - v[1])[mask]
            data["source_heads_equal_alpha_015"][wave] = {
                "mixture": float(v[0][mask].mean()),
                "single": float(v[1][mask].mean()),
                "delta": float(dv.mean()),
                "ci95": bootstrap(dv, u[mask], fi[mask], 20261205),
            }
        for kind, size in (
            ("oof-val", int(n.sum())),
            ("temporal-val", int(n.sum())),
            ("test", int(nt.sum())),
        ):
            f = dest / f"{arm}-{kind}.npy"
            pred = np.load(f, mmap_mode="r")
            assert (
                pred.shape == (size,)
                and pred.dtype == np.float32
                and np.isfinite(pred).all()
            )
        assert digest(f) == data["results"][arm]["test_sha256"]
        if ref in ("strict", "historical"):
            data["submission"] = blend.serialize_submission(
                OUT / f"submission-streams-{ref}.parquet", pred, keys, blend.TEMPLATE
            )
        report["experiments"][ref] = data
    Path(__file__).with_name("results.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
