"""Publish paired source checks and compare label-only versus knowledge-distilled models."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..dec04_readout import ridge
from ..dec04_stack import scores
from ..dec05_e125_packed.panel import json_out
from ..dec05_global_native.panel import OUT as GLOBAL
from ..dec05_native_trajectory.evaluate import split_data
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .panel import OUT

ARMS = ("control", "student")


def main(which):
    phases = ARMS if which == "final" else (which,)
    v, g, l, t, keys, m, c = split_data()
    n, nt = v["M"].to_numpy(), t["M"].to_numpy()
    uid, fid = v["user_id"].to_numpy(), v["feed_id"].to_numpy()
    y = l["target"].to_numpy()
    m = {**m, "early_disjoint": c}
    parent = json.loads((GLOBAL / "results.json").read_bytes())
    panel = json.loads((OUT / "panel.json").read_bytes())
    rec = {
        "protocol": panel,
        "parent_submission_sha256": parent["submissions"]["fixed"]["sha256"],
        "soft_targets": json.loads((OUT / "teachers.json").read_bytes()),
        "fits": {},
        "metrics": {},
        "paired": {},
        "submissions": {},
    }
    for arm in phases:
        fit = json.loads((OUT / f"{arm}-fit.json").read_bytes())
        path = OUT / f"exam-{arm}"
        actual = json.loads((path / "source.json").read_bytes())
        if (
            actual["epochs"] != 5
            or actual["source_seed"] != 6731
            or actual["source_train_feeds"] != panel["n"]
            or actual["selected_fidx_sha256"] != panel["source_fidx_sha256"]
        ):
            raise ValueError(
                f"{arm} does not match the fixed experimental specification"
            )
        if (arm == "student") != ("teachers" in actual) or actual.get(
            "distillation_domain"
        ) != ("random" if arm == "student" else None):
            raise ValueError("Treatment semantics differ")
        averaged = torch.load(path / "swa.pt", map_location="cpu", weights_only=True)[
            "model"
        ]
        original = torch.load(
            path / "epoch-3.pt", map_location="cpu", weights_only=True
        )
        for e in (4, 5):
            ck = torch.load(
                path / f"epoch-{e}.pt", map_location="cpu", weights_only=True
            )
            for k, x in original.items():
                if x.is_floating_point():
                    x.lerp_(ck[k], 1 / (e - 2))
        if original.keys() != averaged.keys() or any(
            not torch.equal(x, averaged[k]) for k, x in original.items()
        ):
            raise ValueError("Source weight averaging differs from epochs 3, 4 and 5")
        rec["fits"][arm] = {
            **fit,
            "swa_sha256": ridge.digest(path / "swa.pt"),
            "source_epoch_sha256": {
                str(e): ridge.digest(path / f"epoch-{e}.pt") for e in range(1, 6)
            },
        }
    if (
        len(phases) > 1
        and rec["fits"]["student"]["initial_sha256"]
        != rec["fits"]["control"]["initial_sha256"]
    ):
        raise ValueError("Control and student had different initial weights")
    rows = {}
    test = {}
    for split, sizes in (("val", n), ("test", nt)):
        prev = np.load(GLOBAL / f"fixed-{split}.npy")
        pred = {"previous": prev}
        for arm in phases:
            area = OUT / f"exam-{arm}"
            swa = np.load(area / f"swa-{split}.npy")
            pred[arm] = swa
            pred[arm + "_mix"] = 0.5 * (prev + ridge.zscore(swa, sizes))
            if split == "val":
                for tag in ("source", "early"):
                    pred[f"{arm}_{tag}"] = np.load(area / f"{tag}-val.npy")
        if split == "val":
            for k, s in pred.items():
                assert s.shape == (n.sum(),) and np.isfinite(s).all()
                metric, signature = scores.official_report(l, s, v, g, m)
                per = ridge.score(n, y, s)
                for w, mask in m.items():
                    np.testing.assert_allclose(
                        per[mask].mean(), metric[w], atol=2e-10, rtol=0
                    )
                rows[k] = per
                rec["metrics"][k] = metric
                if k != "previous" and not k.endswith(("_source", "_early")):
                    write_array(OUT / f"{k}-val.npy", s)
            for w, x in parent["metrics"]["fixed"].items():
                np.testing.assert_allclose(
                    rec["metrics"]["previous"][w], x, atol=2e-10, rtol=0
                )
            rec["organizer"] = signature
        else:
            test = pred
    comparisons = [(a + "_mix", "previous") for a in phases]
    if which == "final":
        comparisons.extend((("student", "control"), ("student_mix", "control_mix")))
    for name, b in comparisons:
        rec["paired"][f"{name}_vs_{b}"] = {
            w: blend.pair(rows[name][mask], rows[b][mask], uid[mask], fid[mask])
            for w, mask in m.items()
        }
    for arm in phases:
        key = arm + "_mix"
        p = OUT / f"{key}-test.npy"
        write_array(p, test[key])
        rec["submissions"][key] = blend.serialize_submission(
            OUT / f"{key}-submission.parquet", test[key], keys, blend.TEMPLATE
        )
    options = ["previous", *(a + "_mix" for a in phases)]
    selected = max(options, key=lambda k: rec["metrics"][k]["early_disjoint"])
    rec["selected_on_clean_early"] = selected
    if which == "final":
        rec["submissions"]["selected"] = blend.serialize_submission(
            OUT / "submission.parquet", test[selected], keys, blend.TEMPLATE
        )
        name = "results.json"
    else:
        name = f"{which}-results.json"
    json_out(OUT / name, rec)
    json_out(Path(__file__).with_name(name), rec)
    print(which, rec["metrics"], rec["submissions"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=[*ARMS, "final"])
    main(p.parse_args().arm)
