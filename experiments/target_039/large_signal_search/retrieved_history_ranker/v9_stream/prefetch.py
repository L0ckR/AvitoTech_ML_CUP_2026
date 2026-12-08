"""Bounded disk-backed look-ahead for v9 source training on complete slates."""
import fcntl
import json
import multiprocessing as mp
import os
import re
import resource
import uuid
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from time import monotonic


MIB = 2**20
MAX_BYTES = 150 * MIB
OWNER = "window.json"
_bank = None


@contextmanager
def directory_lock(path, nonblocking=False):
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield
    finally:
        os.close(fd)


def initialize_worker(limit):
    global _bank
    import numba
    import torch
    from .. import train
    torch.set_num_threads(1)
    numba.set_num_threads(min(2,numba.config.NUMBA_NUM_THREADS))
    _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    ceiling = min(limit, hard) if hard != resource.RLIM_INFINITY else limit
    resource.setrlimit(resource.RLIMIT_FSIZE, (ceiling, ceiling))
    _bank = train.vectors("train")


def build(root, part, generation):
    from . import data
    with directory_lock(root):
        if (root.parent / "generation").read_text() != generation:
            raise RuntimeError("An old prefetch worker cannot publish to a resumed window")
        started = monotonic()
        src = root / "train" / f"{part:03d}.v9ctx"
        existing = src.is_file()
        actual = data.stage_context("train", part, _bank, root)
        if actual != src or not actual.is_file():
            raise ValueError("The v9 producer returned unexpected coordinates")
        return dict(part=part, reused=existing, build_seconds=monotonic()-started,
                    bytes=actual.stat().st_size, pid=os.getpid())


class Window:
    """A run-private spool. Invoke under the training lock and consume once, in order."""

    def __init__(self, folder, plan, start, stop, depth=4, max_bytes=MAX_BYTES):
        if not 2 <= depth <= 8 or not 0 <= start <= stop <= len(plan):
            raise ValueError("Invalid prefetch depth or absolute training interval")
        if not 4*MIB <= max_bytes <= MAX_BYTES:
            raise ValueError("The prefetch byte limit must fit within 150 MiB")
        self.root = Path(folder).resolve() / "v9-context-prefetch"
        self.plan, self.start, self.stop, self.depth = plan, start, stop, depth
        # One temporary/archive inode per slot. Reserve space for directories, marker and FS rounding.
        self.slot_limit = (max_bytes-MIB)//depth
        self.max_bytes = max_bytes
        self.next_index = start
        self.jobs = {}
        self.generation = uuid.uuid4().hex
        self.last_wait_seconds = 0.
        self.last_record = {}

    def slot(self, i):
        return self.root / f"{self.token}-{i:08d}-{int(self.plan[i]):03d}"

    def inspect_slot(self, path, part, remove=False):
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Unexpected prefetch slot {path}")
        with directory_lock(path):
            folder = path/"train"
            entries = set(path.iterdir())
            if entries-{folder} or (folder in entries and (folder.is_symlink() or not folder.is_dir())):
                raise ValueError(f"Refusing to alter non-prefetch files at {path}")
            if folder in entries:
                name = f"{part:03d}.v9ctx"
                partial = re.compile(re.escape(name)+r"\.[a-zA-Z0-9_-]{8}\.staging")
                files = list(folder.iterdir())
                for f in files:
                    if (f.is_symlink() or not f.is_file() or
                            (f.name != name and not partial.fullmatch(f.name))):
                        raise ValueError(f"Unrecognized file in private v9 spool: {f}")
                for f in files:
                    if remove or f.name != name:
                        f.unlink()
                    elif f.stat().st_size > self.slot_limit:
                        raise ValueError(f"Existing artifact exceeds requested slot budget: {f}")
                if remove:
                    folder.rmdir()
            if remove:
                path.rmdir()

    def enter(self):
        marker = self.root / OWNER
        if self.fresh:
            with marker.open("x") as f:
                json.dump(dict(format=1,job=str(self.root.parent),token=uuid.uuid4().hex),f)
        if marker.is_symlink() or not marker.is_file():
            raise ValueError(f"Refusing to adopt a pre-existing directory without an ownership marker: {self.root}")
        cfg = json.loads(marker.read_text())
        if (cfg.get("format") != 1 or cfg.get("job") != str(self.root.parent) or
                not re.fullmatch("[0-9a-f]{32}", cfg.get("token",""))):
            raise ValueError("Spool ownership does not match the current v9 run")
        self.token = cfg["token"]
        generation = self.root/"generation"
        if generation.is_symlink() or (generation.exists() and not generation.is_file()):
            raise ValueError(f"Unexpected generation marker in {self.root}")
        generation.write_text(self.generation)
        keep = {self.slot(i) for i in range(self.start,min(self.stop,self.start+self.depth))}
        pattern = re.compile(re.escape(self.token)+r"-([0-9]{8})-([0-9]{3})")
        for path in self.root.iterdir():
            if path in (marker,generation):
                continue
            match = pattern.fullmatch(path.name)
            if not match:
                raise ValueError(f"Unrecognized contents in private spool: {path}")
            self.inspect_slot(path,int(match[2]),remove=path not in keep)
        self.pool = ProcessPoolExecutor(2,mp_context=mp.get_context("spawn"),
                                        initializer=initialize_worker,initargs=(self.slot_limit,))
        self.fill()

    def __enter__(self):
        try:
            self.root.mkdir(mode=0o700)
            self.fresh = True
        except FileExistsError:
            self.fresh = False
        self.main_lock = directory_lock(self.root,nonblocking=True)
        self.main_lock.__enter__()
        try:
            self.enter()
        except BaseException:
            self.__exit__(None,None,None)
            raise
        return self

    def fill(self):
        while self.next_index < self.stop and len(self.jobs) < self.depth:
            i = self.next_index
            slot = self.slot(i)
            slot.mkdir(mode=0o700,exist_ok=True)
            self.jobs[i] = self.pool.submit(build,slot,int(self.plan[i]),self.generation)
            self.next_index += 1

    def __iter__(self):
        for i in range(self.start,self.stop):
            started = monotonic()
            self.last_record = self.jobs[i].result()
            self.last_wait_seconds = monotonic()-started
            yield int(self.plan[i]),self.slot(i)
            self.inspect_slot(self.slot(i),int(self.plan[i]),remove=True)
            del self.jobs[i]
            self.fill()

    def __exit__(self,*exc):
        try:
            if getattr(self,"pool",None) is not None:
                self.pool.shutdown(wait=True,cancel_futures=True)
        finally:
            self.main_lock.__exit__(*exc)
