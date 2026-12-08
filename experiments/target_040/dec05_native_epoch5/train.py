"""Use the fixed source-dev epoch-5 weights for the same all-parameter CE adaptation as mean epochs 1+2."""

import argparse
import gc
import json

import numpy as np
import torch

from ..dec05_e125_packed.panel import json_out
from ..dec05_native_ft import run as base
from ..dec05_native_ft.finish import net
from ..dec05_native_lambdaloss.train import OUT as LAMBDA
from ..dec05_native_lambdaloss.train import plan, train_arm
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array
from .prepare import E5, OUT, snapshot


def fit(c0, c5, name, ids):
    batches, seed, original, control = plan(c0, name, ids)
    registered = json.loads((OUT / "batch-audit.json").read_text())[name]
    for key in (
        "vfit_sha256",
        "ordered_flat_fidx_sha256",
        "batch_sizes_sha256",
        "steps",
    ):
        assert registered[key] == control[key]
    spec = {
        **control,
        "baseline_source_sha256": control["model_sha256"],
        "model_sha256": E5,
        "source_checkpoint": c5["spec"]["source_checkpoint"],
        "source_selection": c5["spec"]["source_selection"],
    }
    path = train_arm(
        c5,
        name,
        "ce",
        batches,
        seed,
        original,
        spec,
        output_root=OUT,
        reuse_common=False,
        objective_parameters={"ce_mixture": 1.0, "pair_scale": 0.0},
    )
    return path, spec


def infer(path, model, data, ids=None, rows=None):
    if path.exists():
        return
    result = base.score(model, data, ids)
    write_array(path, result if rows is None else result[rows])


def run(stage):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("high")
    _, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(base.GPU_LIMIT / total)
    torch.cuda.reset_peak_memory_stats()
    out = OUT
    cpu_audit = json.loads((out / "source-audit.json").read_text())
    assert cpu_audit["source_sha256"] == E5
    pack, choice = snapshot()
    control = base.context("student", torch.device("cuda"))
    assert control["pack"]["config"] == pack["config"]
    c = {
        **control,
        "pack": pack,
        "spec": {
            **control["spec"],
            "model_sha256": E5,
            "source_checkpoint": str(control["folder"] / "source.pt"),
            "source_selection": choice,
        },
    }
    n = c["val"].feed_sizes
    fixed = json.loads((LAMBDA / "results.json").read_text())
    assert fixed["source_checkpoint_sha256"] == control["spec"]["model_sha256"]
    if stage != "oof":
        name = "forward"
        ck, spec = fit(control, c, name, c["ids"])
        held = np.flatnonzero(c["waves"]["early"] | c["waves"]["late"])
        for label, model in (("after", net(c, ck)), ("before", net(c))):
            infer(out / name / f"{label}.npy", model, c["val"], held)
        from .verify import forward

        forward(c, spec)
    if stage == "temporal":
        return
    assert (out / "forward-results.json").is_file()
    test = None
    u = c["vt"]["user_id"].to_numpy()
    for j, (train, held) in enumerate(c["folds"]):
        name = f"fold{j}"
        dest = out / name
        dest.mkdir(exist_ok=True)
        receipt = dest / "complete.json"
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            assert saved["source_sha256"] == E5
            for name0, sha in saved["files"].items():
                assert blend.sha256(dest / name0) == sha
            continue
        fit_ids = train[c["clean"][train]]
        assert not np.intersect1d(u[fit_ids][u[fit_ids] > 0], u[held][u[held] > 0]).size
        path, spec = fit(control, c, name, fit_ids)
        reference = json.loads((LAMBDA / name / "complete.json").read_text())
        assert (
            reference["protocol"]["ordered_flat_fidx_sha256"]
            == spec["ordered_flat_fidx_sha256"]
        )
        assert reference["protocol"]["batch_sizes_sha256"] == spec["batch_sizes_sha256"]
        rows = np.isin(np.arange(len(n)), held).repeat(n)
        model = net(c, path)
        infer(dest / "after.npy", model, c["val"], held, rows)
        infer(dest / "before.npy", net(c), c["val"], held, rows)
        if test is None:
            test = base.load_eval("test", c["base"], c["val"].device)
        infer(dest / "test.npy", model, test)
        del model
        files = {
            f: blend.sha256(dest / f) for f in ("after.npy", "before.npy", "test.npy")
        }
        json_out(
            receipt,
            {
                "source_sha256": E5,
                "known_train_held_buyer_overlap": 0,
                "files": files,
                "fit": len(fit_ids),
                "held": len(held),
                "steps": spec["steps"],
                "ordered_flat_fidx_sha256": spec["ordered_flat_fidx_sha256"],
                "peak_cuda_reserved": torch.cuda.max_memory_reserved(),
            },
        )
        print(name, "complete", flush=True)
        gc.collect()
    if not (out / "original-test.npy").exists() and test is None:
        test = base.load_eval("test", c["base"], c["val"].device)
    infer(out / "original-test.npy", net(c), test)
    from .verify import complete

    complete(c)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("all", "temporal", "oof"))
    run(ap.parse_args().stage)
