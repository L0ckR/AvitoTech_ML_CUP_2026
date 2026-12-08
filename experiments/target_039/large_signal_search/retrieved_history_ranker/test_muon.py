"""Two deterministic CPU steps against explicit momentum, matrix and AdamW equations."""
import importlib.util
import math
import sys

import torch
from torch import nn

from .muon import SOURCE_PATH, make_optimizers


def orthogonal_step(update):
    # Evaluate the quintic in float64, explicitly rounding its three GEMM
    # results to bfloat16. This calculation does not use the optimizer kernel.
    x = update.to(torch.bfloat16)
    transposed = x.size(0) > x.size(1)
    x = x.T if transposed else x
    norm = x.double().norm().to(torch.bfloat16).clamp_min(1e-7)
    x = (x.double() / norm.double()).to(torch.bfloat16)
    for _ in range(5):
        q = x.double()
        gram = (q @ q.T).to(torch.bfloat16).double()
        poly = (2.0315 * (gram @ gram) - 4.775 * gram).to(torch.bfloat16).double()
        x = (3.4445 * q + poly @ q).to(torch.bfloat16)
    return (x.T if transposed else x).float()


def verify_two_steps():
    model = nn.ModuleDict({"wide": nn.Linear(6, 3), "tall": nn.Linear(2, 5),
                           "head": nn.Linear(3, 1), "embedding": nn.Embedding(4, 3),
                           "unused": nn.Embedding(2, 2)})
    params = dict(model.named_parameters())
    initial_rng = torch.get_rng_state()
    adam, muon = make_optimizers(model)
    expected_muon = {"wide.weight", "tall.weight"}
    assert {p for p in muon.param_groups[0]["params"]} == {params[n] for n in expected_muon}
    assert set(adam.param_groups[0]["params"]) == {params["embedding.weight"], params["head.weight"], params["unused.weight"]}
    assert set(adam.param_groups[1]["params"]) == {p for n, p in params.items() if n.endswith(".bias")}
    w = {n: p.detach().clone() for n, p in params.items()}
    first = {n: torch.zeros_like(p) for n, p in params.items()}
    second = {n: torch.zeros_like(p) for n, p in params.items()}
    observed = []
    with torch.no_grad():
        for step, lr in enumerate((.002, .0013), start=1):
            for opt in (adam, muon):
                for group in opt.param_groups:
                    group["lr"] = lr
            for name, p in params.items():
                if name == "unused.weight":
                    continue
                index = torch.arange(1, p.numel()+1).reshape(p.shape).float()
                g = (index * (step+1)).sin() + (index * (.25+step)).cos()
                p.grad = g
                if name in expected_muon:
                    first[name] = .95 * first[name] + .05 * g
                    lookahead = .05 * g + .95 * first[name]
                    w[name] = (1-lr*.02)*w[name] - lr*.2*math.sqrt(max(p.shape))*orthogonal_step(lookahead)
                else:
                    first[name] = .9*first[name] + .1*g
                    second[name] = .98*second[name] + .02*g.square()
                    ratio = (first[name]/(1-.9**step)) / ((second[name]/(1-.98**step)).sqrt()+1e-8)
                    decay = .02 if p.ndim >= 2 else 0.
                    w[name] = (1-lr*decay)*w[name] - lr*ratio
            adam.step()
            muon.step()
            errors = {n: (v-w[n]).abs().max().item() for n, v in params.items()}
            for n, v in params.items():
                torch.testing.assert_close(v,w[n],rtol=0,atol=2e-7)
            observed.append(errors)
    assert torch.equal(initial_rng, torch.get_rng_state())
    return observed


def verify_actual_partition():
    from .inputs import new_model
    reference = SOURCE_PATH.parent/"reference/avito_ranker/training/optim.py"
    spec = importlib.util.spec_from_file_location("pinned_reference_optim", reference)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    model = new_model()
    rng = torch.get_rng_state()
    opts = make_optimizers(model)
    by_id = {p: n for n, p in model.named_parameters()}
    actual = {by_id[p] for p in opts[1].param_groups[0]["params"]}
    assert actual == module.muon_parameter_names(model)
    all_parameters = [p for opt in opts for group in opt.param_groups for p in group["params"]]
    assert len(set(all_parameters)) == len(all_parameters) == len(by_id)
    assert torch.equal(torch.get_rng_state(), rng)
    return {"muon_matrices":len(actual), "muon_elements":sum(p.numel() for p in opts[1].param_groups[0]["params"])}


def test_two_steps():
    verify_two_steps()


def test_actual_partition():
    verify_actual_partition()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(42)
    print("maximum error by parameter", verify_two_steps())
    print("actual pilot ranker", verify_actual_partition())
