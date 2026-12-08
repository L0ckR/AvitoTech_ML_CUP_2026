"""Verify the legal full split and one randomized loss/update on CPU for each architecture."""

import torch
import numpy as np

from .adapt import (
    Combined,
    GPUBlock,
    data,
    HERE,
    Ranker,
    split_rosters,
    schedule,
    learning_rate,
    make_batch,
    ranking_loss,
    atomic_json,
)


def main():
    torch.set_num_threads(2)
    d = Combined("val")
    fit, groups = split_rosters(d)
    orders = schedule(d, fit, 42)
    block = GPUBlock(d, "cpu")
    bank = torch.from_numpy(np.array(data.vectors("val")))
    source = orders[0][0][:4]
    real = {}
    for arm in ["hstu", "softmax", "hstu_noaux"]:
        torch.manual_seed(42)
        m = Ranker(arm).eval()
        initial = {k: v.clone() for k, v in m.state_dict().items()}
        with torch.autocast("cpu", dtype=torch.bfloat16):
            feat, y, pad = make_batch(block, source, bank)
            s, _ = m(feat, False)
        assert torch.isfinite(s).all() and s.dtype == torch.float32
        # Change both source-only channels everywhere, then replay identical randomized logits.
        base_pos = block.tensors["pos"]
        base_cell = block.tensors["pos_cell"]
        block.tensors["pos"] = base_pos + 13
        block.tensors["pos_cell"] = base_cell + 91
        with torch.autocast("cpu", dtype=torch.bfloat16):
            alt, _, _ = make_batch(block, source, bank)
            o, _ = m(alt, False)
        block.tensors["pos"] = base_pos
        block.tensors["pos_cell"] = base_cell
        torch.testing.assert_close(s, o, atol=0, rtol=0)
        m.train()
        opt = torch.optim.AdamW(
            [
                param
                for k, param in m.named_parameters()
                if k not in ("position.weight", "edge.weight")
            ],
            lr=learning_rate(0, 395),
        )
        with torch.autocast("cpu", dtype=torch.bfloat16):
            s, _ = m(feat, False)
            loss = ranking_loss(s, y, pad, "listnet")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        changed = [
            k for k, p in m.state_dict().items() if not torch.equal(p, initial[k])
        ]
        assert any(k.startswith("layers") for k in changed) and not {
            "position.weight",
            "edge.weight",
        }.intersection(changed)
        real[arm] = dict(
            parameters=sum(p.numel() for p in m.parameters()),
            updated_tensors=len(changed),
            one_step_listnet=float(loss.detach()),
            position_intervention_identical=True,
        )
    receipt = dict(
        groups=groups,
        steps=sum(map(len, orders)),
        epoch_batch_sizes=[len(x) for x in orders],
        rate_first=learning_rate(0, 395),
        rate_last=learning_rate(394, 395),
        one_step_cpu=real,
    )
    atomic_json(HERE / "adapt-preflight.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    main()
