import json
import time
from pathlib import Path

import numpy as np
import torch

from ...observation_model.neural_cache import load_data
from ...frozen_readout.measure import ANCHOR, VAL, FEATURES
from neural_model import HistoryRanker, ranking_loss
from neural_data import collate_feeds

HERE = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(4)
    p = torch.load(ANCHOR, map_location="cpu", weights_only=True)
    print(
        "cpu",
        torch.__version__,
        torch.cuda.is_available(),
        torch.cuda.device_count(),
        flush=True,
    )
    data = load_data(VAL, FEATURES, p)
    model = HistoryRanker(**p["model_params"])
    model.load_state_dict(p["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    meta = data.feeds["timestamp"].to_numpy()
    ix = np.flatnonzero(meta <= 1790110848)
    sz = np.diff(data.offsets)
    hn = np.diff(data.history_offsets)
    order = ix[np.argsort(sz[ix] + hn[ix])]
    times = []
    for pct in [0.2, 0.5, 0.8, 0.95]:
        rows = order[int(len(order) * pct) : int(len(order) * pct) + 32]
        begin = time.monotonic()
        opt.zero_grad(set_to_none=True)
        for k in range(0, 32, 8):
            b = collate_feeds([data[int(i)] for i in rows[k : k + 8]])
            loss = ranking_loss(
                model(b), b["target"], b["candidate_padding"], kind="listnet"
            )
            (loss * 0.25).backward()
        opt.step()
        tm = time.monotonic() - begin
        times.append(
            dict(
                size_percentile=pct,
                seconds=tm,
                mean_candidates=sz[rows].mean(),
                mean_history=hn[rows].mean(),
            )
        )
        print(times[-1], flush=True)
    (HERE / "benchmark.json").write_text(
        json.dumps(
            dict(
                cuda=torch.cuda.is_available(),
                parameters=sum(p.numel() for p in model.parameters()),
                threads=4,
                times=times,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
