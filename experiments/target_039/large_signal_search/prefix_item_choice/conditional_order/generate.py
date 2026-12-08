"""Compute exact, label-free within-buyer permutation ensembles for individual candidates."""

from pathlib import Path
import hashlib
import numpy as np
from ...order_selected_r02.data import torch as torch, digest, write
from ..data import WORK as SOURCE, SUP
from ..model import Sequence, history_data, bank_data

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-prefix-conditional-order")
PHASES = ("adapt", "choice", "organic")
SEEDS = tuple(321721 + i * 25343 for i in range(16))
FLOOR = 0.025


def load_sequence(phase):
    ck = SOURCE / f"{phase}-ordered.pt"
    state = torch.load(ck, map_location="cpu", weights_only=True)
    if phase != "organic":
        state = {
            k.removeprefix("sequence."): v
            for k, v in state.items()
            if k.startswith("sequence.")
        }
    model = Sequence().cuda().eval()
    model.load_state_dict(state, strict=True)
    return model, ck


def zscore(observed, permuted):
    sigma = np.sqrt(permuted.var(axis=1, dtype="f8", ddof=1) + FLOOR**2)
    return np.clip(
        (observed - permuted.mean(axis=1, dtype="f8")) / sigma, -3.0, 3.0
    ).astype("f4")


@torch.inference_mode()
def main():
    WORK.mkdir(exist_ok=True)
    bank = bank_data("val")
    hist = history_data("val")
    n = np.load(SUP / "val/size.npy")
    candidate = np.load(SOURCE / "val-candidate.npy")
    owner = np.repeat(np.arange(len(n), dtype="i4"), n)
    counts = (hist["history"][:, :24] > 0).sum(1).cpu().numpy()
    eligible = (counts[owner] >= 2) & (candidate > 0)
    report = {}
    permkeys = []
    # These random arrays are shared between phases; content identifiers never enter the RNG.
    randos = [
        np.random.default_rng(seed).random(hist["history"].shape, dtype="f4")
        for seed in SEEDS
    ]
    for arr in randos:
        permkeys.append(hashlib.sha256(arr.tobytes()).hexdigest())
    for phase in PHASES:
        net, ck = load_sequence(phase)
        blocks = []
        for ix in range(-1, 16):
            if ix >= 0:
                hist["random"] = torch.from_numpy(randos[ix]).cuda()
            states = []
            for j in range(0, len(n), 512):
                q = torch.arange(j, min(j + 512, len(n)), device="cuda")
                states.append(net.state(q, torch.full_like(q, -1), hist, bank, ix >= 0))
            blocks.append(torch.cat(states))
        states = torch.stack(blocks, 1)
        out = np.lib.format.open_memmap(
            WORK / f"{phase}-cosines.npy", mode="w+", dtype="f4", shape=(len(owner), 17)
        )
        for j in range(0, len(candidate), 8192):
            sl = slice(j, min(len(candidate), j + 8192))
            q = torch.from_numpy(owner[sl]).cuda().long()
            ix = torch.from_numpy(candidate[sl].copy()).cuda().long()
            v = net.target(ix, bank)
            out[sl] = (states[q] * v[:, None, :]).sum(-1).cpu().numpy()
        out.flush()
        assert np.isfinite(out).all() and np.abs(out).max() < 1.0001
        val = np.zeros((len(owner), 3), "f4")
        maxfixed = 0.0
        for j in range(0, len(candidate), 16384):
            sl = slice(j, min(len(candidate), j + 16384))
            xx = np.asarray(out[sl])
            ref = xx[:, 2:]
            val[sl, 0] = zscore(xx[:, 0], ref)
            val[sl, 1] = zscore(xx[:, 1], ref)
            val[sl, 2] = zscore(xx[:, 0], xx[:, 1:])
            disabled = counts[owner[sl]] < 2
            if disabled.any():
                maxfixed = max(maxfixed, float(np.max(np.ptp(xx[disabled], axis=1))))
        assert maxfixed < 1e-5
        val[~eligible] = 0
        np.save(WORK / f"{phase}-signals.npy", val)
        archive = np.load(SOURCE / f"{phase}-ordered-val.npy", mmap_mode="r")[:, 2]
        temp = float(net.temperature.clamp(max=np.log(40.0)).exp().item())
        delta = np.abs(out[:, 0] * temp - archive)
        corr = float(np.corrcoef(out[:, 0], archive)[0, 1])
        assert corr > 0.999
        report[phase] = dict(
            checkpoint_sha256=digest(ck),
            temperature=temp,
            dot_to_saved_bfloat16_correlation=corr,
            mean_original_logit_abs_difference=float(delta.mean()),
            max_null_spread_no_history=maxfixed,
            three_signal_sd=val.std(axis=0, dtype="f8").tolist(),
            cosines_sha256=digest(WORK / f"{phase}-cosines.npy"),
        )
        print(phase, report[phase], flush=True)
    write(
        HERE / "signals.json",
        dict(
            rows=len(owner),
            feeds=len(n),
            valid_rows=int(eligible.sum()),
            feeds_with_two_events=int((counts >= 2).sum()),
            eligible_sha256=hashlib.sha256(eligible.tobytes()).hexdigest(),
            seeds=list(SEEDS),
            random_priority_hashes=permkeys,
            phases=report,
        ),
    )


if __name__ == "__main__":
    main()
