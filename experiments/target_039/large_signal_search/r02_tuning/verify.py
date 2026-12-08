"""Check initialization, frozen logits, sampled validation decisions and the independent metric."""

import hashlib
import json
import numpy as np
import torch
from .run import (
    ANCHOR,
    CACHE,
    CONTROL,
    HERE,
    WORK,
    init_model,
    prediction,
    setup,
    write,
)


def main():
    torch.set_num_threads(2)
    z = setup()
    manifest = json.loads((CACHE / "manifest.json").read_text())
    assert manifest["anchor_sha256"] == hashlib.sha256(ANCHOR.read_bytes()).hexdigest()
    m, _ = init_model(z["p"], CONTROL)
    pool = z["inner_hold"][:48]
    stock = prediction(z, m, pool)
    keep = np.isfinite(stock)
    cached = z["teacher"][z["src"]]
    diff = np.abs(stock[keep] - cached[keep])
    assert diff.max() < 3e-5
    report = json.loads((HERE / "results.json").read_text())
    checks = {}
    for name, num in [("control", 0), ("challenger", report["finalist"])]:
        state = torch.load(
            WORK / f"final-{num}.pt", map_location="cpu", weights_only=True
        )
        n = int(state["step"])
        assert n == 472
        model, _ = init_model(z["p"], state["config"])
        model.load_state_dict(state["model"])
        ids = z["final_hold"][::119]
        cur = prediction(z, model, ids)
        ok = np.isfinite(cur)
        saved = np.load(WORK / f"pred-{num}.npy")
        tol = np.max(np.abs(cur[ok] - saved[ok]))
        assert tol < 3e-5
        changed = [
            k
            for k, v in model.state_dict().items()
            if not torch.equal(v, z["p"]["state_dict"][k])
        ]
        assert len(changed) == len(model.state_dict())
        checks[name] = dict(
            checkpoint_sha256=hashlib.sha256(
                (WORK / f"final-{num}.pt").read_bytes()
            ).hexdigest(),
            prediction_sha256=hashlib.sha256(
                (WORK / f"pred-{num}.npy").read_bytes()
            ).hexdigest(),
            all_changed_tensors=len(changed),
            sampled_comparisons=int(ok.sum()),
            maximum_logit_difference=float(tol),
        )
    write(
        HERE / "verified.json",
        dict(
            anchor_sha256=manifest["anchor_sha256"],
            cached_teacher_rows=int(keep.sum()),
            maximum_teacher_logit_difference=float(diff.max()),
            models=checks,
        ),
    )


if __name__ == "__main__":
    main()
