"""Run the predeclared full refit and its nested temporal comparison sequentially."""
import fcntl
import subprocess
import sys

from .train import WORK


def invoke(module, *args):
    subprocess.run([sys.executable, "-u", "-m", f"{__package__}.{module}", *args], check=True)


if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "series.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for fold in range(5):
            invoke("train", "early", "--fold", str(fold))
        invoke("ladder")
        invoke("train", "all")
        invoke("test")
