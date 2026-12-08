"""Serialize large ranking jobs sharing the local GPU."""
from contextlib import contextmanager
import fcntl

from .train import WORK


@contextmanager
def lease(device):
    if device != "cuda":
        yield
        return
    WORK.mkdir(exist_ok=True, parents=True)
    with (WORK / "ranking-gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield
