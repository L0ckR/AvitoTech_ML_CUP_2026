"""Independently permute physical event tuples on CPU; compare to shuffled position embeddings on GPU."""

import numpy as np
from .generate import HERE, WORK, SOURCE, SUP, SEEDS, PHASES, torch, write
from ..model import Sequence, CONTEXT


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    hist = {
        key: np.load(SOURCE / f"val-{key}.npy")
        for key in ["history", "cat", "type", "source"]
    }
    bank = tuple(
        torch.from_numpy(np.load(SOURCE / f"val-{key}.npy"))
        for key in ["vectors", "codes"]
    )
    sizes = np.load(SUP / "val/size.npy")
    st = np.r_[0, sizes.cumsum()[:-1]]
    rng = np.random.default_rng(320278)
    selected = rng.choice(len(sizes), 192, replace=False)
    candidate = np.load(SOURCE / "val-candidate.npy")
    rows = st[selected] + np.floor(rng.random(len(selected)) * sizes[selected]).astype(
        "i4"
    )
    base = {key: value[selected].copy() for key, value in hist.items()}
    valid = base["history"][:, :CONTEXT] != 0
    owner = torch.arange(len(selected))
    cut = torch.full_like(owner, -1)
    packed = hist["history"].shape
    report = {}
    for phase in PHASES:
        state = torch.load(
            SOURCE / f"{phase}-ordered.pt", map_location="cpu", weights_only=True
        )
        net = Sequence().eval()
        if phase != "organic":
            state = {
                k.removeprefix("sequence."): v
                for k, v in state.items()
                if k.startswith("sequence.")
            }
        net.load_state_dict(state, strict=True)
        v = net.target(torch.from_numpy(candidate[rows]).long(), bank)
        saved = np.load(WORK / f"{phase}-cosines.npy", mmap_mode="r")
        errors = {}
        for j in [-1, 0, 5, 15]:
            altered = {k: x.copy() for k, x in base.items()}
            if j >= 0:
                priority = np.random.default_rng(SEEDS[j]).random(packed, dtype="f4")[
                    selected, :CONTEXT
                ]
                for q in range(len(owner)):
                    # Place the coupled item, category, type, and source into their actual new slots.
                    slots = np.flatnonzero(valid[q])
                    order = slots[np.argsort(priority[q, slots])]
                    for k, x in altered.items():
                        x[q, slots] = base[k][q, order]
            b = {k: torch.from_numpy(x) for k, x in altered.items()}
            q = net.state(owner, cut, b, bank, False)
            test = (v * q).sum(-1).numpy()
            err = float(np.max(np.abs(test - saved[rows, j + 1])))
            assert err < 4e-6, (phase, j, err)
            errors[str(j)] = err
        signal = np.load(WORK / f"{phase}-signals.npy", mmap_mode="r")[rows]
        xx = np.asarray(saved[rows], dtype="f8")
        diffs = np.zeros_like(signal)
        ok = (valid.sum(1) >= 2) & (candidate[rows] > 0)
        for q in np.flatnonzero(ok):
            for k, (val, ref) in enumerate(
                [(0, xx[q, 2:]), (1, xx[q, 2:]), (0, xx[q, 1:])]
            ):
                sd = (
                    (np.sum((ref - ref.mean()) ** 2) / (len(ref) - 1)) + 0.025**2
                ) ** 0.5
                diffs[q, k] = np.clip((xx[q, val] - np.mean(ref)) / sd, -3, 3)
        np.testing.assert_array_equal(diffs, signal)
        report[phase] = dict(
            cpu_physical_shuffle_max_abs=errors,
            independent_conditional_score_bitwise=True,
        )
    write(
        HERE / "verified.json",
        dict(
            feeds=len(selected),
            rows=len(rows),
            columns_checked=[0, 1, 6, 16],
            phases=report,
        ),
    )
    print(report, flush=True)


if __name__ == "__main__":
    main()
