"""Independently replay held state vectors, item matching, and neutral masks on official data."""

import numpy as np
from .states import HERE, WORK, SOURCE, SUP, torch, write
from ..model import Sequence
from ...choice_expert.evaluate import FIT_END


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    n = np.load(SUP / "val/size.npy")
    rng = np.random.default_rng(2431)
    hist = {
        k: torch.from_numpy(np.load(SOURCE / f"val-{k}.npy"))
        for k in ["history", "type", "cat", "source"]
    }
    hist["random"] = torch.from_numpy(
        np.random.default_rng(93761).random(hist["history"].shape, dtype=np.float32)
    )
    bank = tuple(
        torch.from_numpy(np.load(SOURCE / f"val-{k}.npy")) for k in ["vectors", "codes"]
    )
    known = (hist["history"][:, :24] > 0).numpy().any(1)
    candidate = np.load(SOURCE / "val-candidate.npy")
    owner = np.repeat(np.arange(len(n)), n)
    rows = np.r_[
        rng.choice(np.flatnonzero(known[owner] & (candidate > 0)), 4096, replace=False),
        np.flatnonzero(~known[owner])[::81],
        np.flatnonzero(candidate == 0),
    ]
    q = np.unique(owner[rows])
    report = {}
    held = np.repeat(np.load(SUP / "val/timestamp.npy") > FIT_END, n)
    mask = (candidate[held] > 0) & known[owner[held]]
    for arm in ["ordered", "shuffled"]:
        seq = Sequence().eval()
        seq.load_state_dict(
            torch.load(
                SOURCE / f"organic-{arm}.pt", map_location="cpu", weights_only=True
            )
        )
        states = np.load(WORK / f"states-{arm}.npy")
        items = np.load(WORK / f"items-{arm}.npy", mmap_mode="r")
        ix = torch.from_numpy(q)
        expected = seq.state(
            ix, torch.full_like(ix, -1), hist, bank, arm == "shuffled"
        ).numpy()
        expected[~known[q]] = 0
        np.testing.assert_allclose(expected, states[q], atol=3e-6, rtol=0)
        v = seq.target(torch.from_numpy(candidate[rows]).long(), bank).numpy()
        v[candidate[rows] == 0] = 0
        delta = np.abs(v - items[candidate[rows]])
        assert delta.max() < 0.0004
        raw = np.sum(
            states[owner[rows]] * items[candidate[rows]].astype("f4"), axis=1
        ) * float(seq.temperature.exp())
        on = known[owner[rows]] & (candidate[rows] > 0)
        ref = np.load(SOURCE / f"organic-{arm}-val.npy", mmap_mode="r")[rows, 2]
        diff = abs(raw[on] - ref[on])
        corr = np.corrcoef(raw[on], ref[on])[0, 1]
        assert corr > 0.999
        report[arm] = dict(
            candidate_rows=len(rows),
            distinct_feeds=len(q),
            maximum_state_error=float(np.max(np.abs(expected - states[q]))),
            maximum_target_error=float(delta.max()),
            reference_bfloat16_score_correlation=float(corr),
            reference_mean_abs_score=float(diff.mean()),
            reference_max_abs_score=float(diff.max()),
        )
    for seed in [42, 666]:
        actual = np.load(WORK / f"ordered-{seed}.npy")
        off = np.load(WORK / f"input-off-{seed}.npy")
        np.testing.assert_array_equal(actual[~mask], off[~mask])
        report[str(seed)] = dict(
            equal_masked_logits=int((~mask).sum()),
            inside_gate=int(mask.sum()),
            mean_absolute_active_change=float(np.abs(actual[mask] - off[mask]).mean()),
        )
    write(HERE / "verified.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
