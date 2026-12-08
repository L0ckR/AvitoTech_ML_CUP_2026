"""Keep both trained networks fixed and permute only the positions in the existing buyer history."""

import numpy as np
from .states import WORK, HERE, SUP, SOURCE, torch, write
from .run import inputs, score
from .model import ContextRanker
from ..model import bank_data, history_data, Sequence
from ...order_selected_r02.data import canonical
from ...order_selected_r02.evaluate import frozen_context, order, mapped, comb
from ...choice_expert.evaluate import ranked_metrics, FIT_END, TUNE_END


@torch.inference_mode()
def main():
    canonical.set_libraries("cuda")
    z = inputs()
    history = history_data("val")
    bank = bank_data("val")
    seq = Sequence().cuda().eval()
    seq.load_state_dict(
        torch.load(
            SOURCE / "organic-ordered.pt", map_location="cuda", weights_only=True
        )
    )
    groups = np.load(SUP / "val/feed.npy")
    seen = (history["history"][:, :24] != 0).any(1)
    blocks = []
    for j in range(0, len(groups), 512):
        owners = torch.arange(j, min(len(groups), j + 512), device="cuda")
        v = seq.state(owners, torch.full_like(owners, -1), history, bank, True)
        blocks.append(v * seen[owners, None])
    u = torch.cat(blocks)
    q = z["data"].feeds["feed_id"].to_numpy()
    z["buyer"]["reordered"] = u[torch.from_numpy(np.searchsorted(groups, q)).cuda()]
    z["targets"]["reordered"] = z["targets"]["ordered"]
    held = z["tt"] > FIT_END
    outputs = {}
    for seed in [42, 666]:
        p = torch.load(
            canonical.TEACHER / f"seed-{seed}/pretrained.pt",
            map_location="cpu",
            weights_only=True,
        )
        m = ContextRanker(p).cuda().eval()
        m.load_state_dict(
            torch.load(
                WORK / f"ordered-{seed}.pt", map_location="cuda", weights_only=True
            )
        )
        x = score(z, m, z["final_hold"], "reordered")[held]
        outputs[seed] = x
        np.save(WORK / f"reordered-{seed}.npy", x)
    d, ctx = frozen_context(WORK / "keys.parquet")
    f, i, b, anchor, p, w, old, new, cw, arc = ctx
    prior = np.mean([v.astype(float) for v in arc.values()], axis=0)

    def calc(branches):
        return mapped(
            f, i, order(f, i, [branches[42], branches[666], arc[2026]]), prior
        )

    trained = {seed: np.load(WORK / f"ordered-{seed}.npy") for seed in [42, 666]}
    base = {seed: np.load(WORK / f"zero-{seed}.npy") for seed in [42, 666]}
    ref = calc(base)
    real = comb(anchor + (calc(trained) - ref), p, w, f, old, new, cw)
    scramble = comb(anchor + (calc(outputs) - ref), p, w, f, old, new, cw)
    report = {}
    for nm, sel in [
        ("early", d["timestamp"].to_numpy() <= TUNE_END),
        ("late", d["timestamp"].to_numpy() > TUNE_END),
    ]:
        yy = d["target"].to_numpy()[sel]
        values = [
            ranked_metrics(x[sel], f[sel], i[sel], yy) for x in [b, real, scramble]
        ]
        report[nm] = dict(
            real_minus_official=float((values[1][0] - values[0][0]).mean()),
            reordered_minus_official=float((values[2][0] - values[0][0]).mean()),
            real_minus_same_weights_reordered=float(
                (values[1][0] - values[2][0]).mean()
            ),
            mean_abs_raw_model_delta=float(
                np.mean(
                    [np.mean(abs(trained[k][sel] - outputs[k][sel])) for k in trained]
                )
            ),
        )
    write(HERE / "shuffle-probe.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
