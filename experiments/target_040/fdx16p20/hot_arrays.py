"""Stage random-access encoder arrays on the Linux filesystem and verify every copied byte."""
import argparse
import errno
import fcntl
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from avito_ranker.features.trajectory_encoder.files import content_files, corpus_dir
from avito_ranker.paths import root


def locations(source):
    folder = root() / "encoder-hot" / source.parent.name
    stored = folder / source.name
    return stored, stored.with_suffix(".json")


def stamp(source):
    stat = source.stat()
    return dict(source=str(source), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def active_file(source):
    stored, receipt = locations(source)
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if record["source_stamp"] != stamp(source) or record["copy_stamp"] != stamp(stored):
            raise ValueError(f"Changed staged encoder array {source}")
        return stored
    return source


def copy_verified(source, partial, size):
    """Resume an interrupted copy and independently verify the complete destination."""
    for attempt in range(2):
        old = partial.stat().st_size if partial.exists() else 0
        resume = old if old <= size and attempt == 0 else 0
        sha = hashlib.sha256()
        buf = bytearray(128 << 10)
        view = memoryview(buf)
        pos = 0
        failures = 0
        with source.open("rb", buffering=0) as left, partial.open("r+b" if resume else "wb") as right:
            right.seek(resume)
            while pos < size:
                try:
                    n = left.readinto(view if failures == 0 else view[:16 << 10])
                except OSError as exc:
                    if exc.errno not in (errno.ENOMEM, errno.ENOBUFS, errno.EAGAIN) or failures >= 15:
                        raise
                    failures += 1
                    time.sleep(min(2, .1*failures))
                    left.seek(pos)
                    continue
                if not n:
                    raise OSError(f"Short read from {source} at {pos} of {size}")
                failures = 0
                sha.update(view[:n])
                if pos+n > resume:
                    right.write(view[max(resume-pos,0):n])
                pos += n
        with partial.open("rb") as result:
            if hashlib.file_digest(result,"sha256").digest() == sha.digest():
                return sha.hexdigest()
        if not resume:
            break
    raise ValueError(f"Staging changed {source}")


def stage(source):
    stored, receipt = locations(source)
    stored.parent.mkdir(parents=True, exist_ok=True)
    with stored.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if active_file(source) != source:
            return
        a = np.load(source, mmap_mode="r")
        before = stamp(source)
        if a.offset + a.nbytes != before["bytes"]:
            raise ValueError(f"Incomplete source array {source}")
        partial = stored.with_suffix(".partial")
        digest = copy_verified(source,partial,before["bytes"])
        if stamp(source) != before:
            raise ValueError(f"Staging changed {source}")
        partial.replace(stored)
        wait = receipt.with_suffix(".pending")
        wait.write_text(json.dumps(dict(source_stamp=before, copy_stamp=stamp(stored), sha256=digest)) + "\n")
        wait.replace(receipt)
        print(source.name, before["bytes"], digest, flush=True)


def release(source):
    stored,receipt=locations(source)
    if not receipt.exists():
        return
    with stored.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if active_file(source)!=stored:
            return
        if not stored.resolve().is_relative_to((root()/"encoder-hot").resolve()) or stored.resolve()==source.resolve():
            raise ValueError(f"Invalid staging copy {stored}")
        receipt.unlink()
        stored.unlink()
        print("released staging copy",stored.name,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", choices=["all", "no_test", "window1", "window2", "window3"])
    args = p.parse_args()
    content = "partial" if args.corpus in ("all", "no_test") else "full"
    folder = corpus_dir(args.corpus)
    for source in [content_files(content)[0], *(folder / (k + ".npy") for k in
                  ("tok_item", "tok_et", "tok_es", "tgt_new", "tgt_fe_multi"))]:
        stage(source)
