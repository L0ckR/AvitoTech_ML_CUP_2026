"""Numerically compare the exact archived Kaggle r02 ListNet source and the formula on masked lists."""

import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .run import HERE, CACHE, ANCHOR, save
import polars as pl


def main():
    file = Path("/tmp/avito-fulltrain/train-r02/run.py")
    src = ast.literal_eval(ast.parse(file.read_text()).body[0].value)["neural_model.py"]
    sha = hashlib.sha256(src.encode()).hexdigest()
    receipt = json.loads((ANCHOR.parent / "run.json").read_text())
    assert sha == receipt["source_sha256"]["neural_model.py"]
    tree = ast.parse(src)
    tree.body = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "ranking_loss"
    ]
    assert len(tree.body) == 1
    env = {"torch": torch, "F": F}
    exec(compile(tree, str(file), "exec"), env)
    raw = (
        pl.read_parquet(CACHE / "validation.parquet", columns=["feed_id", "raw", "target"])
        .group_by("feed_id")
        .agg("raw", "target")
        .sort("feed_id")
    )
    rng = np.random.default_rng(17344)
    ix = rng.choice(len(raw), 64, replace=False)
    raw = raw[ix]
    size = raw["raw"].list.len().to_numpy()
    N = size.max()
    b = np.zeros((len(ix), N), "f4")
    y = np.zeros_like(b)
    valid = np.arange(N) < size[:, None]
    b[valid] = raw["raw"].explode().to_numpy()
    y[valid] = raw["target"].explode().to_numpy()
    b[-1] = 1.0
    y[-1] = 0.0
    s = torch.tensor(b, requires_grad=True)
    loss = env["ranking_loss"](s, torch.from_numpy(y), torch.from_numpy(~valid), kind="listnet")
    loss.backward()
    positive = y.sum(1)
    z = np.where(valid, b.astype("f8"), -np.inf)
    z -= np.max(z, axis=1)[:, None]
    prob = np.exp(z)
    prob /= prob.sum(1)[:, None]
    truth = y / positive.clip(1)[:, None]
    g = (prob - truth) * (positive > 0)[:, None] / (positive > 0).sum()
    err = float(np.max(np.abs(g - s.grad.numpy())))
    assert err < 3e-8
    save(
        HERE / "archived-listnet.json",
        dict(
            archived_source=str(file),
            source_sha256=sha,
            matches_recorded_config=receipt["config"]["loss"] == "listnet",
            batch_size=len(raw),
            one_synthetic_empty_label_feed=True,
            padded_rows=int((~valid).sum()),
            max_abs_gradient_error=err,
            padding_gradient_max=float(np.abs(s.grad.numpy()[~valid]).max()),
            zero_label_feed_gradient_max=float(np.abs(s.grad.numpy()[-1]).max()),
        ),
    )


if __name__ == "__main__":
    main()
