"""Measure future matched choices after removing position and on close, same-category alternatives."""

import json
import numpy as np
import torch
from .stage import HERE, WORK
from .train import data, Ranker, score_rows, CHANNELS, BATCH, ARMS


@torch.inference_mode()
def main():
    d = data("source")
    hold = d["hold"]
    report = {}
    for arm in ARMS:
        state = torch.load(WORK / (arm + ".pt"), map_location="cuda", weights_only=True)
        m = Ranker(state["mean"], state["dev"]).cuda().eval()
        m.load_state_dict(state)
        groups = {
            key: dict(pairs=0, points=0.0, feeds=0)
            for key in ("all", "three_nearest", "near_same_category")
        }
        for a in range(0, len(hold), BATCH):
            q = torch.from_numpy(hold[a : a + BATCH]).cuda()
            ix = d["rows"][q]
            safe = ix.clamp_min(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score = score_rows(m, d, CHANNELS[arm], safe.flatten()).reshape(
                    ix.shape
                )
                if a == 0:
                    folded = (
                        score_rows(m, d, CHANNELS[arm], safe.flip(1).flatten())
                        .reshape(ix.shape)
                        .flip(1)
                    )
                    torch.testing.assert_close(folded, score, rtol=2e-5, atol=2e-5)
            delta = score[:, :1] - score[:, 1:]
            valid = ix[:, 1:] >= 0
            samecat = d["base"][safe[:, 0], 5, None] == d["base"][safe[:, 1:], 5]
            near = torch.arange(7, device="cuda")[None, :] < 3
            for key, mask in [
                ("all", valid),
                ("three_nearest", valid & near),
                ("near_same_category", valid & near & samecat),
            ]:
                count = mask.sum(1)
                rows = count != 0
                pts = (((delta > 0).float() + 0.5 * (delta == 0)) * mask).sum(1)
                groups[key]["pairs"] += int(count.sum().item())
                groups[key]["feeds"] += int(rows.sum().item())
                groups[key]["points"] += float((pts[rows] / count[rows]).sum().item())
        report[arm] = {
            k: dict(
                pairs=v["pairs"], feeds=v["feeds"], accuracy=v["points"] / v["feeds"]
            )
            for k, v in groups.items()
        }
    (HERE / "source-choices.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
