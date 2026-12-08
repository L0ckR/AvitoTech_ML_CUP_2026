"""Separate the sampled softmax denominator from candidate-context changes on real train feeds."""

from pathlib import Path

import numpy as np
import torch
from avito_ranker.data.flatten import read_flat

from ..dec04_neural.content import RAW
from ..dec04_neural.density import insert_covis
from ..fdx_pilot.train import compact_train
from .run import LIMIT, OUT, SEED, commit_json, corrected, roster, sampled, warm


def log_mass(logits, mask):
    return torch.logsumexp(logits.masked_fill(~mask, -torch.inf), 1)


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    t, src, p, _, _ = roster()
    m = t["M"].to_numpy()[src]
    off = t["cand_off"].to_numpy()[src]
    y = read_flat("train", "cand_target")
    rng = np.random.default_rng(SEED + 31)
    ids = []
    for lo, hi in ((24, 128), (129, 216), (217, 300)):
        pool = rng.permutation(np.flatnonzero((m >= lo) & (m <= hi)))
        seq = [i for i in pool if 0 < y[off[i] : off[i] + m[i]].sum() < LIMIT][:64]
        ids.extend(seq)
    ids = np.array(ids)
    source = src[ids]
    dev = torch.device("cpu")
    d = compact_train(t, source, RAW, dev, 256)
    insert_covis("train", source, d)
    model = warm(dev).eval()
    stats = {}
    for ix in range(0, len(ids), 4):
        b = d.gather(np.arange(ix, ix + 4), with_positions=True)
        ranked = 1.0 - torch.from_numpy(p[ids[ix : ix + 4]])[:, None]
        with torch.no_grad():
            v = model(b)
            full = v - 0.55 * ranked * torch.log1p(b.position.float().clamp_min(0) / 8)
            logz = torch.logsumexp(full.masked_fill(~b.candidate_mask, -torch.inf), 1)
            for k in range(4):
                c, q, _ = sampled(b, 211 * ix + k)
                slots = c.candidate_row - b.candidate_row[:, 0, None]
                fixed = full.gather(1, slots)
                new = model(c) - 0.55 * ranked * torch.log1p(
                    c.position.float().clamp_min(0) / 8
                )
                cu = corrected(fixed, c, q)
                ci = corrected(new, c, q)
                key = ("<=128", "129..216", "217..300")[ix // 64]
                bucket = stats.setdefault(key, [])

                err = new - fixed
                err -= ((err * c.candidate_mask).sum(1) / c.candidate_mask.sum(1))[
                    :, None
                ]
                moved = (err.abs() * c.candidate_mask).sum(1) / c.candidate_mask.sum(1)
                bucket.extend(
                    torch.stack(
                        [
                            log_mass(fixed, c.candidate_mask) - logz,
                            log_mass(cu, c.candidate_mask) - logz,
                            (log_mass(cu, c.candidate_mask) - logz).exp() - 1,
                            log_mass(ci, c.candidate_mask)
                            - log_mass(cu, c.candidate_mask),
                            moved,
                        ],
                        1,
                    )
                    .double()
                    .tolist()
                )
    report = {
        k: {
            "feeds": 64,
            "draws_per_feed": 4,
            "mean_sampled_logZ_minus_full": float(np.mean(v, axis=0)[0]),
            "mean_corrected_logZ_minus_full": float(np.mean(v, axis=0)[1]),
            "mean_corrected_relative_mass_error": float(np.mean(v, axis=0)[2]),
            "mean_corrected_logZ_shift_from_reencoding": float(np.mean(v, axis=0)[3]),
            "mean_abs_within_slate_logit_shift_from_reencoding": float(
                np.mean(v, axis=0)[4]
            ),
        }
        for k, v in stats.items()
    }
    commit_json(OUT / "source-probe.json", report)
    commit_json(Path(__file__).with_name("source-probe.json"), report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
