"""Intervene on raw older/newer history events in the frozen epoch-five A5 student."""

import gc
import json
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from avito_ranker.model import Ranker
from avito_ranker.model.blocks import tf32_matmul
from avito_ranker.model.config import RankerConfig
from avito_ranker.model.inputs import InputView
from ..dec05_e125_packed.panel import json_out
from ..dec05_native_ft.run import load_eval
from ..dec05_student_expand.checkpoint import FILES, DEST, STUDENT
from ..dec05_teacher_gate.student import memory_batch
from ..fdx_pilot import blend
from ..fdx_pilot.train import write_array

OUT = DEST.parent.parent / "dec05_student_stale_category"
TREATMENTS = (("raw", 0), ("skip8", 8), ("trim8", -8), ("skip32", 32), ("trim32", -32))
HISTORY = (
    "history_unit",
    "history_has_embedding",
    "history_category",
    "history_event_type",
    "history_event_source",
)
CAP = 768 * (1 << 20)
BUDGET = 1536
FEEDS = 12


def intervention(batch, k):
    if k == 0:
        return batch
    length = (batch.history_length - abs(k)).clamp_min(0)
    width = batch.history_mask.shape[1]
    t = torch.arange(width, device=batch.device)
    take = (t + max(k, 0)).clamp_max(width - 1)
    mask = t[None, :] < length[:, None]
    fields = {}
    for name in HISTORY:
        block = getattr(batch, name).index_select(1, take)
        fields[name] = block.masked_fill(
            ~(mask[:, :, None] if block.ndim == 3 else mask), 0
        )
    return replace(batch, history_length=length, history_mask=mask, **fields)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT / "inference.json").exists():
        return
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("The A5 GPU inference needs CUDA")
    available, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction(CAP / total)
    while available < 2300 * (1 << 20):
        print("waiting for free GPU memory", available, flush=True)
        time.sleep(20)
        available, total = torch.cuda.mem_get_info()
    st = torch.load(FILES["source"], map_location="cpu", weights_only=True, mmap=True)
    ref = json.loads((DEST / "results.json").read_text())
    sha = blend.sha256(FILES["source"])
    assert (
        ref["selection"]["checkpoints"]["source"] == sha
        and ref["selection"]["selected"] == "source"
    )
    cfg = RankerConfig.from_dict(st["config"])
    model = Ranker(cfg).cuda().eval()
    model.load_state_dict(st["model"])
    bare = InputView(tuple(c for c in cfg.view.columns if c.file.startswith("ctx_")))
    assert len(bare.columns) == 20 and len(cfg.view.columns) == 28
    report = dict(
        checkpoint_sha256=sha,
        checkpoint=str(FILES["source"]),
        budget_bytes=CAP,
        batch_candidates=BUDGET,
        max_feeds=FEEDS,
        model_sources=ref["selection"]["student_train_sha"],
        common_roster_sha=ref["selection"]["source_sha"],
        splits={},
    )
    for s in ("val", "test"):
        ready = OUT / f"{s}-infer.json"
        if ready.exists():
            report["splits"][s] = json.loads(ready.read_text())
            continue
        d = load_eval(s, bare, "cpu")
        assert d.view == cfg.view and d.device.type == "cpu"
        ids = np.arange(d.n_feeds)
        cached = all((OUT / f"{k}-{s}.npy").exists() for k, _ in TREATMENTS)
        arrs = {
            k: (
                np.load(OUT / f"{k}-{s}.npy", mmap_mode="r")
                if cached
                else np.full(d.n_candidates, np.nan, "f4")
            )
            for k, _ in TREATMENTS
        }
        plan = d.plan_batches(ids, BUDGET, FEEDS)
        if cached:
            # An interrupted report may have already written all five atomic files. Verify a complete batch
            # at every observed (batch, padded candidate, padded history) shape using the same checkpoint.
            sample = {}
            for ix, pack in enumerate(plan):
                shape = (
                    len(pack),
                    (d.feed_sizes[pack].max() + 15) // 16,
                    max(1, (min(256, d.history_lengths[pack].max()) + 63) // 64),
                )
                sample.setdefault(shape, ix)
            plan = [plan[ix] for ix in sorted(sample.values())]
        saved_rows = 0
        probe = {}
        elapsed = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for b, sub in enumerate(plan):
            batch = memory_batch(d.gather(sub), "cuda")
            batch = replace(batch, target=None, position=None)
            rows = batch.candidate_row[batch.candidate_mask].cpu().numpy()
            saved_rows += len(rows)
            do_probe = (
                not probe
                and batch.history_length.max().item() > 64
                and batch.candidate_mask.sum() > 32
            )
            with tf32_matmul(True), torch.autocast("cuda", dtype=torch.bfloat16):
                for key, k in TREATMENTS:
                    adj = intervention(batch, k)
                    dense = model.dense_features(adj)
                    res = model(adj, dense)
                    observed = res[batch.candidate_mask].float().cpu().numpy()
                    if cached:
                        np.testing.assert_array_equal(observed, arrs[key][rows])
                    else:
                        arrs[key][rows] = observed
                    if do_probe:
                        assert (
                            adj.inputs.data_ptr() == batch.inputs.data_ptr()
                            and adj.candidate_category.data_ptr()
                            == batch.candidate_category.data_ptr()
                        )
                        if k == 0:
                            original = dense.clone()
                            np.testing.assert_array_equal(
                                res.cpu().numpy(), model(adj).cpu().numpy()
                            )
                        else:
                            for ix, L in enumerate(adj.history_length.tolist()):
                                start = max(0, k)
                                assert L == max(
                                    0, int(batch.history_length[ix]) - abs(k)
                                )
                                for field in HISTORY:
                                    torch.testing.assert_close(
                                        getattr(adj, field)[ix, :L],
                                        getattr(batch, field)[ix, start : start + L],
                                        rtol=0,
                                        atol=0,
                                    )
                                assert adj.history_mask[ix].sum().item() == L
                            change = (
                                (dense - original)[batch.candidate_mask].float().abs()
                            )
                            probe[key] = dict(
                                max_dense_change=float(change.max()),
                                changed_dense_columns=int(
                                    (change.amax(0) > 1e-6).sum()
                                ),
                                cached_inputs_equal=bool(
                                    torch.equal(adj.inputs, batch.inputs)
                                ),
                            )
                        del dense, res, adj
            if (b + 1) % 450 == 0:
                print(
                    s,
                    b + 1,
                    "batches",
                    len(ids),
                    round(time.monotonic() - elapsed, 1),
                    flush=True,
                )
        for key, a in arrs.items():
            assert np.isfinite(a).all()
            if not cached:
                write_array(OUT / f"{key}-{s}.npy", a)
        ref_raw = np.load(STUDENT / f"source-{s}.npy")
        err = np.abs(arrs["raw"] - ref_raw)
        assert err.mean() < 0.035 and np.quantile(err, 0.99) < 0.12
        assert set(probe) == {key for key, cut in TREATMENTS if cut} and all(
            a["max_dense_change"] > 0 for a in probe.values()
        )
        peak = torch.cuda.max_memory_reserved()
        assert peak <= CAP
        rec = dict(
            rows=d.n_candidates,
            feeds=d.n_feeds,
            measured_pass_seconds=time.monotonic() - elapsed,
            recovered_predictions=cached,
            measured_rows=saved_rows,
            measured_batches=len(plan),
            measurement_scope="all distinct batch shapes replayed bitwise"
            if cached
            else "full split",
            probe=probe,
            stored_mae=float(err.mean()),
            stored_abs_p99=float(np.quantile(err, 0.99)),
            peak_torch_reserved_bytes=peak,
            peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
            cached_columns=[c.file for c in cfg.view.columns],
            outputs={k: blend.sha256(OUT / f"{k}-{s}.npy") for k, _ in TREATMENTS},
        )
        json_out(ready, rec)
        report["splits"][s] = rec
        del d, arrs, batch
        gc.collect()
        torch.cuda.empty_cache()
        print("finished", s, rec["stored_mae"], peak, flush=True)
    for p in (OUT / "inference.json", Path(__file__).with_name("inference.json")):
        json_out(p, report)


if __name__ == "__main__":
    run()
