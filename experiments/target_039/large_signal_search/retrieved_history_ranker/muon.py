"""Build the AdamW + Muon pair on PyTorch 2.8 or newer.

PyTorch v2.8.0 has no Muon. Its v2.9.0 optimizer module works unchanged
with 2.8. To stage the missing module on a fresh installation, run
`python -m experiments.target_039.large_signal_search.retrieved_history_ranker.muon --prepare`.
Only the explicit preparation command accesses the network.
"""
from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import sys

import torch
from torch import nn

SOURCE = "https://raw.githubusercontent.com/pytorch/pytorch/v2.9.0/torch/optim/_muon.py"
SOURCE_SHA = "abaa98c693e0ece4f9143a6bdc49496c9c317d81b6af40939c0a197583492097"
SOURCE_PATH = Path("/tmp/avito-retrieved-history-ranker/public-pytorch-2.9-muon.py")


@lru_cache(maxsize=1)
def muon_class():
    if hasattr(torch.optim, "Muon"):
        return torch.optim.Muon
    if not SOURCE_PATH.is_file():
        raise FileNotFoundError(f"Stage upstream Muon with python -m {__spec__.name} --prepare")
    code = SOURCE_PATH.read_bytes()
    if hashlib.sha256(code).hexdigest() != SOURCE_SHA:
        raise ValueError(f"Unexpected PyTorch Muon source at {SOURCE_PATH}")
    # Relative imports in the upstream module require its normal torch.optim package.
    name = "torch.optim._muon"
    spec = importlib.util.spec_from_file_location(name, SOURCE_PATH)
    module = importlib.util.module_from_spec(spec)
    exec(compile(code, str(SOURCE_PATH), "exec"), module.__dict__)
    sys.modules[name] = module
    return module.Muon


def make_optimizers(model, lr=0.002, weight_decay=0.02):
    """Partition as in avito_ranker/training/optim.py. Return [AdamW, Muon]."""
    hidden = {module.weight for module in model.modules()
              if isinstance(module, nn.Linear) and min(module.weight.shape) > 1}
    params = list(model.parameters())
    adam = [p for p in params if p not in hidden]
    adamw = torch.optim.AdamW(
        [{"params": [p for p in adam if p.ndim >= 2], "weight_decay": weight_decay},
         {"params": [p for p in adam if p.ndim < 2], "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.98))
    muon = muon_class()([p for p in params if p in hidden], lr=lr, weight_decay=weight_decay,
                        momentum=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw")
    return [adamw, muon]


def prepare():
    from tempfile import NamedTemporaryFile
    from urllib.request import urlopen

    if SOURCE_PATH.is_file() and hashlib.sha256(SOURCE_PATH.read_bytes()).hexdigest() == SOURCE_SHA:
        return
    with urlopen(SOURCE, timeout=20) as response:
        code = response.read()
    if hashlib.sha256(code).hexdigest() != SOURCE_SHA:
        raise ValueError("Unexpected contents for upstream PyTorch v2.9.0 Muon")
    SOURCE_PATH.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=SOURCE_PATH.parent, delete=False) as tmp:
        tmp.write(code)
    Path(tmp.name).replace(SOURCE_PATH)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare", action="store_true", required=True)
    cli.parse_args()
    prepare()
    print(SOURCE_PATH)
