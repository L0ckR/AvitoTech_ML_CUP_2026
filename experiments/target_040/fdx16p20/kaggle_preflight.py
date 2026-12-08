"""Exercise the full published logical batch on the assigned accelerator before staging 39 GB."""
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import shutil
import tomllib

import torch
from avito_ranker.features.trajectory_encoder import train


def main():
    source = Path(os.environ["FDX_SOURCE"])
    out = Path("/kaggle/working")
    config = source/"paths.toml"
    config.write_text('[configs]\nrecipes = "configs/recipes"\n')
    os.environ["AVITO_PATHS"] = str(config)
    runtime = dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),sm=torch.cuda.get_device_capability(),
                   gpus=torch.cuda.device_count(),native_bf16=torch.cuda.is_bf16_supported(including_emulation=False),
                   memory=Path("/proc/meminfo").read_text().splitlines()[0],
                   scratch_free=shutil.disk_usage("/tmp").free,
                   versions={n:importlib.metadata.version(n) for n in ("numpy","numba","polars","triton")})
    print("FDX preflight " + json.dumps(runtime), flush=True)
    (out/"runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")
    torch.set_num_threads(4)
    recipe = tomllib.loads((source/"configs/recipes/encoder.toml").read_text())
    torch.manual_seed(recipe["training"]["seed"])
    model = train.build_model(40_251_463,recipe["model"],recipe["variants"]["id64"])
    seed = hashlib.sha256(memoryview(model.id_emb.weight.detach().numpy()).cast("B")).hexdigest()
    print("FDX initialized ID weight SHA-256 " + seed, flush=True)
    runtime["initial_id_sha256"] = seed
    (out/"runtime.json").write_text(json.dumps(runtime,indent=2)+"\n")
    del model
    gc.collect()
    runpy.run_module(__package__+".encoder_batch_check",run_name="__main__")
    shutil.copyfile(Path(__file__).with_name("encoder-batch-check.json"),out/"full-batch.json")


if __name__ == "__main__":
    main()
