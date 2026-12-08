"""Export frozen chronological or shuffled buyer states and the corresponding learned item targets."""

from pathlib import Path
import numpy as np
from ...order_selected_r02.data import torch as torch, write, digest
from ..data import SUP, WORK as SOURCE
from ..model import Sequence, bank_data, history_data

HERE = Path(__file__).resolve().parent
WORK = Path("/tmp/avito-prefix-item-choice-r02")
ARMS = ("zero", "ordered", "shuffled")


@torch.inference_mode()
def main():
    WORK.mkdir(exist_ok=True)
    bank = bank_data("val")
    history = history_data("val")
    selected = np.load(SUP / "val/feed.npy")
    cand = np.load(SOURCE / "val-candidate.npy")
    assert np.array_equal(np.load(SUP / "val/cand_idx.npy") < 0, cand == 0)
    n = len(selected)
    results = {}
    for arm in ARMS[1:]:
        ck = SOURCE / f"organic-{arm}.pt"
        net = Sequence().cuda().eval()
        net.load_state_dict(torch.load(ck, map_location="cuda", weights_only=True))
        states = np.empty((n, 64), "f4")
        for j in range(0, n, 512):
            q = torch.arange(j, min(j + 512, n), device="cuda")
            z = net.state(q, torch.full_like(q, -1), history, bank, arm == "shuffled")
            states[j : j + len(q)] = z.cpu().numpy()
        unique = np.unique(cand)
        out = np.lib.format.open_memmap(
            WORK / f"items-{arm}.npy", mode="w+", dtype="f2", shape=(len(bank[0]), 64)
        )
        out[0] = 0
        for j in range(0, len(unique), 8192):
            idx = unique[j : j + 8192]
            sub = torch.as_tensor(idx, device="cuda").long()
            v = net.target(sub, bank)
            out[idx] = v.half().cpu().numpy()
        out[0] = 0.0
        out.flush()
        have = (history["history"][:, :24] != 0).any(1).cpu().numpy()
        assert np.allclose(np.linalg.norm(states, axis=1), 1.0, atol=3e-6)
        states[~have] = 0
        np.save(WORK / f"states-{arm}.npy", states)
        results[arm] = dict(
            feeds=n,
            nonempty=int(have.sum()),
            known_candidate_rows=int((cand > 0).sum()),
            unique_candidate_indices=len(unique),
            model_sha256=digest(ck),
            states_sha256=digest(WORK / f"states-{arm}.npy"),
        )
    write(HERE / "states.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    main()
