"""Measure a bounded CPU-only six-shard window, including interruption and resume."""
import argparse
import json
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import torch

from . import data, learn, prefetch
from .. import evaluate as ev, train


def occupied(folder):
    seen = {}
    for path in folder.rglob("*"):
        try:
            st = path.stat()
        except FileNotFoundError:
            continue
        seen[(st.st_dev,st.st_ino)] = st.st_blocks*512
    return sum(seen.values())


def verify_inputs(observed,bank):
    for r in observed:
        if not r["checked_against_original"]:
            sh,ds = data.prepare("train",r["part"],bank,"cpu")
            assert learn.digest(ds.xt.numpy()) == r["input_sha"]
            r["checked_against_original"] = True
            del ds,sh


def verify(folder, reference, uninterrupted=False):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    bank = train.vectors("train")
    plan = [264,335,319,233,0,1] if uninterrupted else [264,335,319,335,233,0]
    observed = []
    peak = [0]
    closed = threading.Event()
    def poll():
        while not closed.wait(.04):
            peak[0] = max(peak[0],occupied(folder))
    meter = threading.Thread(target=poll,daemon=True)
    meter.start()
    started = time.monotonic()
    cutoff = len(plan) if uninterrupted else 2
    before_resume = []
    try:
        for start in ((0,) if uninterrupted else (0,cutoff)):
            with prefetch.Window(folder,plan,start,len(plan),depth=4,max_bytes=96*prefetch.MIB) as window:
                for index,(part,root) in enumerate(window,start=start):
                    before = time.monotonic()
                    sh,ds = data.prepare("train",part,bank,"cpu",context_root=root)
                    prepare_seconds = time.monotonic()-before
                    sha = learn.digest(ds.xt.numpy())
                    source = reference/f"{part}.json"
                    if source.is_file():
                        assert sha == json.loads(source.read_text())["input_sha"]
                    observed.append(dict(index=index,part=part,feeds=len(sh),candidates=len(sh.iid),
                                         input_sha=sha,checked_against_original=source.is_file(),
                                         stalls=window.last_wait_seconds,prepare=prepare_seconds,
                                         producer=window.last_record))
                    print(observed[-1],flush=True)
                    del ds,sh
                    # The simultaneous CPU simulation stands in only for the measured GPU interval.
                    time.sleep(3.1)
                    if not uninterrupted and start == 0 and index+1 == cutoff:
                        break
            if not uninterrupted and start == 0:
                before_resume = [str(p.relative_to(folder)) for p in sorted(folder.rglob("*.v9ctx"))]
                assert len(before_resume) >= 2
        wall = time.monotonic()-started
    finally:
        closed.set()
        meter.join()
    assert not list(folder.rglob("*.v9ctx")) and not list(folder.rglob("*.staging"))
    assert [r["part"] for r in observed] == plan
    if uninterrupted:
        assert not any(r["producer"]["reused"] for r in observed)
    else:
        assert observed[1]["input_sha"] == observed[3]["input_sha"]
        assert any(r["producer"]["reused"] for r in observed[cutoff:])
    assert len({r["producer"]["pid"] for r in observed[:2]}) == 2
    assert peak[0] <= 96 * prefetch.MIB
    verify_inputs(observed,bank)
    # Confirm that a foreign file in a marker-protected spool is preserved.
    foreign = folder/"v9-context-prefetch"/"foreign.txt"
    foreign.write_text("ownership check")
    try:
        with prefetch.Window(folder,plan,len(plan),len(plan),depth=4,max_bytes=96*prefetch.MIB):
            raise AssertionError("Window adopted foreign data")
    except ValueError as exc:
        assert "Unrecognized contents" in str(exc) and foreign.read_text() == "ownership check"
    return dict(plan=plan,workers=2,depth=4,max_bytes=96*prefetch.MIB,peak_disk_bytes=peak[0],
                poll_seconds=.04,simulated_gpu_seconds=3.1,real_cpu_prepare=True,elapsed_seconds=wall,
                resume_index=None if uninterrupted else cutoff,retained_before_resume=before_resume,foreign_preserved=True,
                complete_spool_drained=True,rows=observed,
                stall_excluding_both_starts=sum(r["stalls"] for j,r in enumerate(observed) if j not in (0,cutoff)),
                stall_all_seconds=sum(r["stalls"] for r in observed))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reference",type=Path,default=Path("/tmp/avito-v9-context-cache-audit"))
    cli.add_argument("--report",type=Path,default=Path(__file__).with_name("prefetch-check.json"))
    cli.add_argument("--reuse-resume-proof",action="store_true",
                     help="Use a previously completed restart phase and recheck any missing uncached digests")
    args=cli.parse_args()
    with tempfile.TemporaryDirectory(prefix="avito-v9-prefetch-proof-") as tmp:
        if args.reuse_resume_proof:
            report=json.loads(args.report.read_text())
            assert report["resume_index"] == 2 and len(report["rows"]) == 6
            torch.set_num_threads(2)
            verify_inputs(report["rows"],train.vectors("train"))
        else:
            report=verify(Path(tmp),args.reference)
    ev.write_report(args.report,report)
    with tempfile.TemporaryDirectory(prefix="avito-v9-steady-proof-") as tmp:
        report["uninterrupted"]=verify(Path(tmp),args.reference,uninterrupted=True)
    ev.write_report(args.report,report)
    print(args.report,report["peak_disk_bytes"],report["stall_all_seconds"],flush=True)


if __name__ == "__main__":
    main()
