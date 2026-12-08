"""Check the bounded-memory encoder against the original forward, two heads and optimizer."""
from copy import deepcopy
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import numpy as np
import torch
from avito_ranker.features.trajectory_encoder import train
from avito_ranker.features.trajectory_encoder.tables import ItemTables

from . import encoder_memory as mem


def audit(device_name="cuda"):
    rng = np.random.default_rng(2211)
    torch.manual_seed(339)
    device = torch.device(device_name)
    codes = rng.integers(-127,128,(2048,128),dtype=np.int8)
    items = SimpleNamespace(tab=torch.tensor(codes,device=device),has=torch.rand(2048,device=device)>.1,
                            cat=torch.randint(0,8,(2048,),device=device),slot=torch.arange(2048,device=device)%253,
                            logq=torch.randn(2048,device=device))
    items.rep = ItemTables.rep.__get__(items)
    other = object.__new__(mem.HostItems)
    other.host_metadata = True
    other.cached_pool = None
    for key in ("tab","has","cat","slot","logq"):
        setattr(other,key,mem.HostArray(getattr(items,key).cpu().numpy(),device))
    cfg=dict(d=96,layers=2,heads=6,dropout=.05)
    original = train.build_model(252,cfg,dict(d_id=32,id_bias=True))
    host = mem.move_model(deepcopy(original),device)
    original = original.to(device)
    histories = torch.randint(0,2048,(9,23),device=device)
    event = torch.randint(0,8,histories.shape,device=device)
    ids = torch.randint(0,2048,(216,),device=device)
    pool = torch.cat((ids[:11],torch.randint(0,2048,(188,),device=device)))
    ordered = []
    with TemporaryDirectory() as tmp:
        for model,table,chunked in ((original,items,False),(host,other,True)):
            torch.manual_seed(1019)
            sparse = [p for k,p in model.named_parameters() if k.startswith(("id_emb.","id_bias."))]
            opt = (mem.MappedSparseAdam(sparse,lr=.01,folder=tmp) if chunked else torch.optim.SparseAdam(sparse,lr=.01))
            with torch.autocast("cuda",dtype=torch.bfloat16):
                rep = table.rep(model,histories,id_drop=.3)
                h = model.encode(rep,event,event)
            result = []
            for name in train.HEADS:
                query = model.query(h.reshape(-1,model.d).float(),name)
                scale = model.logit_scale.exp().clamp(max=100)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    fn = mem.tiled_softmax if chunked else train.sampled_softmax
                    result.append(fn(model,table,query,ids,pool,scale,.3,**({"chunk":71} if chunked else {})))
            (result[0][0]+.5*result[1][0]).backward()
            opt.step()
            ordered.append(dict(states=h.detach().cpu(),losses=[(a.item(),b.item()) for a,b in result],
                                weights={k:p.detach().cpu().clone() for k,p in model.named_parameters() if k.startswith(("id_emb.","id_bias."))},
                                gradients={k:p.grad.detach().to_dense().cpu() for k,p in model.named_parameters() if p.grad is not None}))
    a,b = ordered
    torch.testing.assert_close(a["states"],b["states"],atol=0,rtol=0)
    np.testing.assert_allclose(a["losses"],b["losses"],rtol=2e-6,atol=1e-6)
    errors = {k:float((a["gradients"][k]-g).abs().max()) for k,g in b["gradients"].items()}
    ratios = {k:float(torch.linalg.vector_norm(a["gradients"][k]-g)/torch.linalg.vector_norm(a["gradients"][k]).clamp_min(1e-6))
              for k,g in b["gradients"].items()}
    # CUDA bf16 matrix gradients sum tiles in a different order. Compare the observed update as well.
    for k in ratios:
        if ratios[k]>.02:
            raise ValueError(f"{k}: relative gradient difference {ratios[k]}")
    updated = {k:float((a["weights"][k]-p).abs().max()) for k,p in b["weights"].items()}
    rms = {k:float((a["weights"][k]-p).square().mean().sqrt()) for k,p in b["weights"].items()}
    above = {k:int(((a["weights"][k]-p).abs()>1e-3).sum()) for k,p in b["weights"].items()}
    # The same coalesced gradient isolates the optimizer and file storage from GEMM rounding.
    with TemporaryDirectory() as tmp:
        identical = a["gradients"]["id_emb.weight"].to_sparse(1).coalesce()
        gpu_parameter = torch.nn.Parameter(torch.zeros_like(a["weights"]["id_emb.weight"], device=device))
        cpu_parameter = torch.nn.Parameter(torch.zeros_like(a["weights"]["id_emb.weight"]))
        native = torch.optim.SparseAdam([gpu_parameter], lr=.01)
        mapped = mem.MappedSparseAdam([cpu_parameter], lr=.01, folder=tmp)
        for _ in range(2):
            gpu_parameter.grad = identical.to(device)
            cpu_parameter.grad = identical
            native.step()
            mapped.step()
        same_gradient_error = float((gpu_parameter.detach().cpu()-cpu_parameter.detach()).abs().max())
        assert same_gradient_error < 2e-7
    record = dict(parts=4,negative_items=len(pool),positions=len(ids),history_states_bit_equal=True,
                  original=a["losses"],offloaded=b["losses"],max_parameter_gradient_error=max(errors.values()),
                  max_relative_gradient_l2=max(ratios.values()),sparse_update_max_error=updated,
                  sparse_update_rms=rms,sparse_elements_over_1e_3=above,
                  sparse_elements={k:p.numel() for k,p in b["weights"].items()},
                  identical_sparse_gradient_two_step_max_error=same_gradient_error,
                  torch_version=torch.__version__,cuda=torch.version.cuda,device=device_name)
    dest="encoder-memory-check.json" if device.type=="cuda" else "encoder-cpu-memory-check.json"
    Path(__file__).with_name(dest).write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    audit(p.parse_args().device)
