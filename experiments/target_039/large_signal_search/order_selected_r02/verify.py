"""Replay saved models in the original GPU batching and on stratified CPU slates."""

import numpy as np
from .data import HERE, WORK, ARMS, canonical, torch, write, digest
from .run import SEEDS, val_source, scores
from experiments.neural_fulltrain_20261117.compare import ordinal


@torch.inference_mode()
def main():
    canonical.set_libraries("cuda")
    d, held, raw = val_source(canonical.load_state(42))
    sizes = np.diff(d.offsets)
    pp = held[np.argsort(sizes[held], kind="stable")]
    ids = pp[np.linspace(0, len(pp) - 1, 48, dtype=int)]
    ip = np.concatenate([np.arange(d.offsets[k], d.offsets[k + 1]) for k in ids])
    key_order = np.argsort(ip)
    row = np.minimum(np.searchsorted(ip[key_order], raw["idx"].to_numpy()), len(ip) - 1)
    use = ip[key_order][row] == raw["idx"].to_numpy()
    assert use.sum() == len(ip)
    f = raw["feed_id"].to_numpy()[use]
    i = raw["item_id"].to_numpy()[use]
    y = raw["target"].to_numpy()[use]
    info = {}
    for seed in SEEDS:
        p = canonical.load_state(seed)
        d.set_normalization(p["normalization"])
        m = canonical.model_from(p, "cuda").eval()
        for arm in ARMS:
            dest = WORK / f"{arm}-{seed}.pt"
            m.load_state_dict(torch.load(dest, map_location="cpu", weights_only=True))
            m.cuda()
            replay = scores(m, d, held, raw)
            origin = np.load(WORK / f"{arm}-{seed}.npy")
            gpu_err = np.abs(replay - origin)
            gpu_ranks = ordinal(
                raw["feed_id"].to_numpy(), raw["item_id"].to_numpy(), replay
            ) != ordinal(raw["feed_id"].to_numpy(), raw["item_id"].to_numpy(), origin)
            print(
                seed,
                arm,
                "gpu_max_abs",
                float(gpu_err.max()),
                "gpu_rank_diff",
                int(gpu_ranks.sum()),
                flush=True,
            )
            m.cpu()
            vals = []
            for j in range(0, len(ids), 8):
                b = canonical.device_batch([d[k] for k in ids[j : j + 8]], "cpu")
                vals.append(m(b)[~b["candidate_padding"]].numpy())
            fresh = np.concatenate(vals)[key_order][row[use]]
            err = np.abs(fresh - origin[use])
            ranks = ordinal(f, i, fresh) != ordinal(f, i, origin[use])
            info[f"{seed}_{arm}"] = dict(
                same_device_max_logit_difference=float(gpu_err.max()),
                same_device_mean_logit_difference=float(gpu_err.mean()),
                same_device_changed_ranks=int(gpu_ranks.sum()),
                same_device_changed_positive_ranks=int(
                    (gpu_ranks & (raw["target"].to_numpy() > 0)).sum()
                ),
                cpu_max_logit_difference=float(err.max()),
                cpu_mean_logit_difference=float(err.mean()),
                cpu_changed_ranks=int(ranks.sum()),
                cpu_changed_positive_ranks=int((ranks & (y > 0)).sum()),
                weight_sha256=digest(dest),
            )
    write(
        HERE / "verified.json",
        dict(
            gpu_complete_rows=len(raw),
            cpu_feeds=len(ids),
            cpu_rows=len(ip),
            length_range=[int(sizes[ids].min()), int(sizes[ids].max())],
            replay=info,
        ),
    )
    assert all(
        v["same_device_max_logit_difference"] < 1e-4
        and v["same_device_changed_positive_ranks"] == 0
        for v in info.values()
    ), info


if __name__ == "__main__":
    main()
