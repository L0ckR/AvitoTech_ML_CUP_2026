"""Verify checkpoint arithmetic and restart behavior using four genuine, sparse v9 snapshots."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch

import numpy as np
import torch

from . import collect as c
from .. import data, learn
from ... import evaluate as ev, train


def must_reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("Invalid checkpoint operation was accepted")


def main():
    torch.set_num_threads(1)
    start = monotonic()
    indices = [64, 128, 256, 512]
    paths = {i: c.RAW / f"{i}.pt" for i in indices}
    original = {i: ev.sha(p) for i, p in paths.items()}
    states = {i: c.cpu_load(p) for i, p in paths.items()}
    reference = {}
    for k, tensor in states[512]["model"].items():
        values = [s["model"][k].numpy() for s in states.values()]
        if k in c.BUFFER_NAMES:
            if any(v.tobytes() != values[0].tobytes() for v in values[1:]):
                raise ValueError("Native v9 normalization changed")
            reference[k] = torch.from_numpy(values[0].copy())
        else:
            reference[k] = torch.from_numpy(np.mean(np.stack(values), axis=0, dtype=np.float64))
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        # Exercise the native post-commit hook in isolation using an actual source state.
        raw = folder / "native"
        raw.mkdir()
        c.link_resume(paths[512],raw / "resume.pt")
        side = folder / "producer"
        with patch.multiple(c, RAW=raw, OUT=side, ENDS=(512,)):
            c.capture(raw,480)
            assert not side.exists()
            c.capture(raw,512)
            c.capture(raw,512)
            captured=side / "spool" / "512" / "512.pt"
            assert captured.samefile(raw / "resume.pt") and ev.sha(captured)==original[512]
        links = folder / "capture"
        partial = folder / "partial.pt"
        for i, p in paths.items():
            c.link_resume(p, links / f"{i}.pt")
            c.link_resume(p, links / f"{i}.pt")
        first = c.padvance(partial, indices, links, require_optimizer=False, max_index=128)
        if [r["index"] for r in first["records"]] != [64,128]:
            raise AssertionError("Wrong restart location")
        # A stop after committing a partial but before unlinking its consumed source.
        c.link_resume(paths[128], links / "128.pt")
        replay = c.padvance(partial, indices, links, require_optimizer=False, max_index=128)
        if replay["records"] != first["records"] or c.tensors_sha(replay["sums"]) != c.tensors_sha(first["sums"]):
            raise AssertionError("Resume duplicated an already committed contribution")
        c.link_resume(paths[64], links / "128.pt")
        must_reject(lambda: c.padvance(partial, indices, links, False))
        (links / "128.pt").unlink()
        missing = folder / "missing"
        must_reject(lambda: c.padvance(partial, indices, missing, False, native_tail=paths[512]))
        broken = dict(states[256], model=dict(states[256]["model"]))
        broken["model"]["f_mean"] = broken["model"]["f_mean"].clone()
        broken["model"]["f_mean"][0] += 1
        must_reject(lambda: c.append(replay, broken, c.receipt(broken, "smoke")))
        must_reject(lambda: c.append(replay, states[512], c.receipt(states[512], original[512])))
        fallback = folder / "fallback.pt"
        prefix = c.padvance(partial, indices, links, False, max_index=256)
        c.store(fallback,c.cpu_load(partial))
        acc = c.padvance(partial, indices, links, False)
        info = c.finish(acc, states[512], folder)
        # Interruption right after the last resume rename can instead use the repaired native last.
        other = c.padvance(fallback, indices, missing, False, native_tail=paths[512])
        if (len(prefix["records"])!=3 or other["records"][-1]["source_kind"]!="repaired_native_milestone"
                or c.tensors_sha(other["sums"]) != c.tensors_sha(acc["sums"])):
            raise AssertionError("Final boundary repair did not retain the exact sum")
        restored64 = c.cpu_load(folder / "512-weights-f64.pt")
        restored = c.cpu_load(folder / "512.pt")
        expected = {k:v.to(states[512]["model"][k].dtype) for k,v in reference.items()}
        for k in expected:
            assert restored64[k].numpy().tobytes()==reference[k].numpy().tobytes(), k
            assert restored["model"][k].numpy().tobytes()==expected[k].numpy().tobytes(), k
        repeated = c.finish(other, states[512], folder)
        assert info == repeated
        net = data.source_model().eval()
        learn.cpu_heads(net, "cpu")
        sh, ds = data.prepare("val", 0, train.vectors("val"), "cpu")
        ids = np.array([np.flatnonzero((sh.size >= lo) & (sh.size < hi))[0] for lo,hi in ((30,40),(70,80))])
        batch = ds.gather(ids)
        batch.pop("y",None)
        logits = []
        with torch.inference_mode(), torch.autocast("cpu",dtype=torch.bfloat16):
            for model in (restored["model"], expected, states[512]["model"]):
                net.load_state_dict(model)
                logits.append(net(batch)[batch["cmask"]].float().cpu().numpy())
        if not np.array_equal(logits[0].view("u4"),logits[1].view("u4")) or np.array_equal(logits[0],logits[2]):
            raise AssertionError("Independent CPU mean failed the real forward check or reproduced unchanged last weights")
    assert {i:ev.sha(p) for i,p in paths.items()}==original
    info.pop("mean_checkpoint_sha")
    info.pop("full_precision_sha")
    note=dict(scope="sparse arithmetic and recovery only; genuine 64/128/256/512 snapshots, no dense first-epoch window",
              indices=indices, actual_source_checkpoint_sha=original,
              source_steps={i:s["step"] for i,s in states.items()}, source_parts={i:s["records"][-1]["part"] for i,s in states.items()},
              production_windows={e:[e-31,e] for e in c.ENDS}, official_val_smoke_feeds=sh.feed[ids].tolist(),
              forecast_candidates=len(logits[0]), numpy_f64_element_mismatches=0,numpy_f32_element_mismatches=0,
              forward_f32_bits_mismatched=0, max_abs_logit_difference_to_last=float(np.abs(logits[0]-logits[2]).max()),
              native_hook_same_inode=True,native_hook_skips_outside_windows=True,same_commit_idempotent=True,
              checkpoint_files_preserved=True,interrupted_after_commit_and_before_unlink_recovered=True,
              bad_buffer_rejected=True,wrong_order_rejected=True,wrong_same_index_commit_rejected=True,
              missing_intermediate_rejected=True,final_native_boundary_recovered=True,quality_evaluated=False,
              elapsed_seconds=monotonic()-start,**info)
    ev.write_report(Path(__file__).with_name("smoke.json"),note)
    print(note,flush=True)


if __name__=="__main__":
    main()
