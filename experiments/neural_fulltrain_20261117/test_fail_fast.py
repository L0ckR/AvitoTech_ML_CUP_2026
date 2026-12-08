"""CPU-only fake child-process regression tests; never starts ML or Kaggle."""

import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kaggle_neural import RUNTIME, run_seed_jobs


def is_running(pid):
    try:
        # Killed orphan descendants can briefly remain zombies under PID 1.
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@unittest.skipUnless(os.name == "posix", "Kaggle process-group behavior is POSIX")
class FailFastTests(unittest.TestCase):
    def test_later_failure_kills_running_group_and_never_launches_third_seed(self):
        with tempfile.TemporaryDirectory(prefix="avito-failfast-") as directory:
            root = Path(directory)
            report = {"state": "running", "seeds": {}}

            def state(seed, status, **details):
                report["seeds"][str(seed)] = {"state": status, **details}
                if status == "failed":
                    report.update(state="failed", failed_seed=seed)
                (root / "campaign.json").write_text(json.dumps(report))

            def worker(seed, device, child):
                (root / f"worker-{seed}").write_text(str(device))
                with (root / f"seed-{seed}.log").open("w") as log:
                    if seed == 666:
                        descendant = (
                            "import os,signal,time;from pathlib import Path;"
                            "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
                            f"Path({str(root/'descendant.pid')!r}).write_text(str(os.getpid()));"
                            "print('descendant ready',flush=True);time.sleep(60)"
                        )
                        code = (
                            "import os,signal,subprocess,sys,time;from pathlib import Path;"
                            "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
                            f"Path({str(root/'parent.pid')!r}).write_text(str(os.getpid()));"
                            f"subprocess.Popen([sys.executable,'-u','-c',{descendant!r}]);"
                            "print('parent ready',flush=True);time.sleep(60)"
                        )
                    else:
                        code = (
                            "import time;from pathlib import Path;"
                            f"p=Path({str(root/'descendant.pid')!r});"
                            "deadline=time.monotonic()+5\n"
                            "while not p.exists() and time.monotonic()<deadline: time.sleep(.01)\n"
                            "assert p.exists();print('intentional failure',flush=True);raise SystemExit(7)"
                        )
                    child([sys.executable, "-u", "-c", code], phase="training", log=log)
                return seed

            started = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "seed 42 failed"):
                run_seed_jobs([666, 42, 2026], [0, 1], worker, state, terminate_timeout=.15)
            self.assertLess(time.monotonic() - started, 5)
            self.assertFalse((root / "worker-2026").exists())
            self.assertEqual(report["state"], "failed")
            self.assertEqual(report["failed_seed"], 42)
            self.assertEqual(report["seeds"]["666"]["state"], "cancelled")
            self.assertEqual(report["seeds"]["2026"]["state"], "cancelled")
            self.assertIn("intentional failure", (root / "seed-42.log").read_text())
            for name in ("parent.pid", "descendant.pid"):
                self.assertFalse(is_running(int((root / name).read_text())))

    def test_failure_prevents_prediction_launch_after_completed_training(self):
        stopped, between = threading.Event(), threading.Event()
        def state(seed, status, **details):
            if status == "failed":
                stopped.set()

        with tempfile.TemporaryDirectory(prefix="avito-phase-cancel-") as directory:
            root = Path(directory)

            def worker(seed, device, child):
                with (root / f"seed-{seed}.log").open("w") as log:
                    if seed == 666:
                        child([sys.executable, "-u", "-c", "print('training finished')"], phase="training", log=log)
                        between.set()
                        self.assertTrue(stopped.wait(3))
                        child([sys.executable, "-u", "-c", f"from pathlib import Path;Path({str(root/'prediction_started')!r}).touch()"],
                              phase="predicting", log=log)
                    else:
                        self.assertTrue(between.wait(3))
                        child([sys.executable, "-u", "-c", "raise SystemExit(2)"], phase="training", log=log)

            with self.assertRaisesRegex(RuntimeError, "seed 42 failed"):
                run_seed_jobs([666, 42, 2026], [0, 1], worker, state, terminate_timeout=.15)
            self.assertFalse((root / "prediction_started").exists())

    def test_success_keeps_requested_order_and_compiles_packaged_runtime(self):
        states = {}
        with tempfile.TemporaryDirectory(prefix="avito-seed-success-") as directory:
            def worker(seed, device, child):
                with (Path(directory) / f"seed-{seed}.log").open("w") as log:
                    child([sys.executable, "-u", "-c", f"print({seed})"], phase="training", log=log)
                return seed

            result = run_seed_jobs([666, 42, 2026], [0, 1], worker,
                                   lambda seed, status, **details: states.update({seed: status}))
            self.assertEqual(result, [666, 42, 2026])
            self.assertEqual(set(states.values()), {"completed"})
            compile(RUNTIME, "packaged-runtime.py", "exec")


if __name__ == "__main__":
    unittest.main()
