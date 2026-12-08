"""Save and independently score the first complete strict checkpoint while later epochs train."""

from pathlib import Path
import subprocess, sys
import torch

WORK = Path("/tmp/avito-reference-audit")
SOURCE = Path("/tmp/avito-ml-cup-2026/baseline/neural_baseline.py")


def main():
    snapshot = torch.load(
        WORK / "neural16/model.pt", weights_only=True, map_location="cpu"
    )
    if snapshot["epoch"] != 1:
        print("The strict run has already passed the first-epoch snapshot")
        return
    path = WORK / "neural16-epoch1.pt"
    torch.save(snapshot, path)
    subprocess.run(
        [
            sys.executable,
            str(SOURCE),
            "--device",
            "cuda",
            "predict",
            "--data",
            str(WORK / "data"),
            "--model",
            str(path),
            "--output",
            str(WORK / "neural16-epoch1-validation.parquet"),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
