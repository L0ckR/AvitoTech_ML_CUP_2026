"""Audit the submitted notebook by importing the untouched ZIP modules."""

import hashlib
import json
import re
import sys
from pathlib import Path
from zipfile import ZipFile
from ..dec04_neural.archive_model import ARCHIVE
from ..dec04_native.panel import OUT as NATIVE

OUT = NATIVE.parent / "dec05_e125_parity"
SRC = Path(".cache/target040/dec04_neural/e125/source-epoch2.pt")


def archive():
    with ZipFile(ARCHIVE) as z:
        notebook = json.loads(z.read("notebooks/E125/avito-e125-aux-prod-order.ipynb"))
        text = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
        cfg = json.loads(
            re.search(r"cfg = json.loads\(r'''(.*?)'''\)", text, re.S).group(1)
        )
        files = {
            s: hashlib.sha256(z.read(s)).hexdigest()
            for s in z.namelist()
            if s.endswith(("data.py", "run_nn.py", "model.py", ".ipynb"))
        }
    package = str(ARCHIVE) + "/model-training/common"
    if package not in sys.path:
        sys.path.insert(0, package)
    from avito import data, run_nn

    if str(ARCHIVE) not in run_nn.__file__:
        raise ValueError("Wrong archive module")
    return data, run_nn, {**run_nn.DEFAULTS, **cfg}, files


def save(name, value):
    OUT.mkdir(parents=True, exist_ok=True)
    for root in (OUT, Path(__file__).parent):
        path = root / name
        tmp = path.with_suffix(".pending")
        tmp.write_text(json.dumps(value, indent=2) + "\n")
        tmp.replace(path)
