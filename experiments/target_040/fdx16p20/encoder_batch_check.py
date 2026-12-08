"""Exercise both published heads and both optimizers at the maximum logical batch width."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import tomllib
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.features.trajectory_encoder import files, train
from avito_ranker.features.trajectory_encoder.tables import ItemTables
from . import encoder_memory as mem


class SyntheticItems:
    rep = ItemTables.rep

    def __init__(self, device, *_args, **_kwargs):
        self.n_id = 32767
        n = self.n_id + 1
        rng = np.random.default_rng(83)
        self.tab = mem.HostArray(rng.integers(-127, 128, (n, 128), dtype=np.int8), device)
        self.has = torch.ones(n, device=device, dtype=torch.bool)
        self.slot = torch.arange(n, device=device, dtype=torch.int32)
        self.cat = self.slot % 12
        self.corpus_items = self.slot
        self.logq = torch.zeros(n, device=device)

    def set_sampling_correction(self, *_args):
        pass


class SyntheticCorpus:
    def __init__(self, device, *_args):
        self.lens_np = np.full(510, 256, np.int64)
        self.lens = torch.from_numpy(self.lens_np).to(device)
        self.off = torch.arange(0, 511 * 256, 256, device=device)
        self.item = torch.randint(32768, (510 * 256,), device=device, dtype=torch.int32)
        self.et = self.item % 9 + 1
        self.es = self.item % 5
        self.feed_opens = self.item[:, None].expand(-1, 4)
        self.tgt = {"new": self.item}
        self.start_tgt = {key: self.item[:510] for key in train.HEADS}

    def batches(self, *_args):
        return [np.arange(510)]


if __name__ == "__main__":
    torch.set_num_threads(4)
    recipe = tomllib.loads(files.recipe_file().read_text())
    recipe["training"]["epochs"] = 1
    mark = monotonic()
    with TemporaryDirectory() as folder, mem.offloaded(Path(folder)), \
            patch.object(train, "CorpusOnGpu", SyntheticCorpus), patch.object(train, "ItemTables", SyntheticItems), \
            patch.object(train, "LOG_EVERY", 1):
        model = train.fit_encoder("all", "id128_bias", recipe, torch.device("cuda"), lambda s: print(s, flush=True))
    torch.cuda.synchronize()
    assert torch.isfinite(model.id_emb.weight).all() and model.id_bias.weight.abs().max() > 0
    record = dict(logical_tokens=510 * 257, positions_per_head=65536, negatives=16384,
                  steps=1, synthetic=True, seconds=round(monotonic() - mark, 3),
                  allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                  reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
    Path(__file__).with_name("encoder-batch-check.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record, flush=True)
