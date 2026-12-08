"""Check actual choices with the production-position nuisance removed and positions matched."""

import json
import numpy as np
from .source import SEED, batch, source
from .data import HERE, WORK, NX, NH, NQ, NM, CUT
from .model import torch, SetRanker


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    ro, D = source()
    held = np.random.default_rng(SEED).permutation(
        np.flatnonzero(ro["timestamp"].to_numpy() > CUT)
    )[:18432]
    out = {}
    for arm in ["direct", "real", "sham", "close_real", "close_sham"]:
        m = SetRanker().cuda().eval()
        m.load_state_dict(torch.load(WORK / (arm + "-action.pt"), weights_only=True))
        stat = {
            name: np.zeros(4, "f8")
            for name in ["all", "position_matched", "same_category_position_matched"]
        }
        for k in range(0, len(held), 384):
            d = batch(D, held[k : k + 384])
            v, c, u, a = [d[j] for j in ["v", "cat", "u", "aux"]]
            h = slice(NX, NX + NH)
            qs = slice(NX + NH + NM, None)
            _, s, h, b = m.structures(
                v[:, :NX], c[:, :NX], v[:, h], c[:, h], a[:, NQ:-1], u
            )
            q = m.tokens(v[:, qs], c[:, qs])
            cat = c[:, qs]
            pos = a[:, :NQ]
            z = m.score(q, s, h, b, True)
            which = cat[:, :1] >= -1
            which = which & (cat[:, 1:] >= -1)
            close = which & ((pos[:, :1] - pos[:, 1:]).abs() <= 2)
            for name, good in [
                ("all", which),
                ("position_matched", close),
                ("same_category_position_matched", close & (cat[:, :1] == cat[:, 1:])),
            ]:
                ok = (z[:, :1] > z[:, 1:]).float() + 0.5 * (
                    z[:, :1] == z[:, 1:]
                ).float()
                good_n = good.sum(1)
                row = good_n > 0
                stat[name] += [
                    (ok * good).sum().item(),
                    good.sum().item(),
                    ((ok * good).sum(1)[row] / good_n[row]).sum().item(),
                    row.sum().item(),
                ]
        out[arm] = {
            key: dict(
                pairs=int(a[1]),
                per_pair=float(a[0] / a[1]),
                feeds=int(a[3]),
                per_feed=float(a[2] / a[3]),
            )
            for key, a in stat.items()
        }
    (HERE / "real-choices.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
