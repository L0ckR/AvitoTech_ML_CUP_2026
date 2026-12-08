"""Measure the two gathers on the same real shuffled train feeds, without a second train matrix."""
import argparse
from dataclasses import fields
import hashlib
import mmap
import os
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.features.names import ENCODER_INPUTS
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training.train import TrainingRecipe, read_exploration_probability

from neural_prepare import write_json
from . import ranker_data, ranker_pack
from .ranker_host_gather import HostGatherSplit


class SampleInputs:
    def __init__(self, rows, values, n):
        self.rows, self.values, self.shape = rows, values, (n, values.shape[1])

    def __getitem__(self, idx):
        offsets = np.searchsorted(self.rows, idx)
        if not np.array_equal(self.rows[offsets], idx):
            raise ValueError('Unmeasured row reached the compact sample')
        return self.values[offsets]


def check():
    view = InputView(tuple(c for c in TrainingRecipe.read(recipe_dir() / 'student_wide.toml').model.view.columns
                           if c.file not in ENCODER_INPUTS))
    with patch.dict(os.environ, AVITO_RANKER_RAM_INPUTS='0', AVITO_RANKER_HOST_GATHER='0'):
        regular = ranker_data.host_split('train', view, 'cuda', 256, resident=False)
    regular.set_domain_mix(read_exploration_probability(regular.feed_sizes))
    plan = regular.plan_batches(np.arange(regular.n_feeds), 8192, 128, True, np.random.default_rng(951))
    batches = [plan[i] for i in [0,1,2,100,500,1000]]
    selected = np.concatenate(batches)
    rows = np.unique(np.concatenate([off + np.arange(size) for off, size in
                                     zip(regular.candidate_offsets[selected], regular.feed_sizes[selected], strict=True)]))
    inputs = regular.inputs
    for array in inputs.arrays:
        array._mmap.madvise(mmap.MADV_RANDOM)
    values = ranker_pack.transform(inputs.arrays, inputs.columns, rows)
    # Both modes share exactly one compact host matrix and gather the same original row ids.
    regular.inputs = ranker_data.HostArray(SampleInputs(rows, values, regular.n_candidates), torch.device('cuda'))
    fast = HostGatherSplit(**vars(regular), cpu_history_offsets=read_feeds('train')['hist_off'].to_numpy().astype('i8'))
    metrics = {'native': [], 'single_transfer': []}
    compared, digest = set(), hashlib.sha256()
    for i, ids in enumerate(batches):
        expected, actual = regular.gather(ids, True), fast.gather(ids, True)
        for field in fields(expected):
            a, b = getattr(expected, field.name), getattr(actual, field.name)
            if a is None:
                assert b is None
                continue
            assert a.shape == b.shape and a.dtype == b.dtype, field.name
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), field.name
            compared.add(field.name)
        digest.update(actual.inputs.cpu().numpy().tobytes())
        del expected, actual
        for rep in range(3):
            modes = [('native', regular), ('single_transfer', fast)]
            if (i + rep) % 2:
                modes.reverse()
            for mode, split in modes:
                torch.cuda.synchronize()
                start = time.monotonic()
                result = split.gather(ids, True)
                torch.cuda.synchronize()
                metrics[mode].append(1000 * (time.monotonic() - start))
                del result
    return dict(sample_rows=len(rows), source_feed_counts=[len(b) for b in batches],
                data_only_cuda_peak_reserved_mb=torch.cuda.max_memory_reserved() / 2**20,
                byte_identical_padded_fields=sorted(compared), inputs_sha256=digest.hexdigest(),
                gather_wall_median_ms={key: statistics.median(values) for key, values in metrics.items()},
                gather_wall_ms=metrics,
                scope='Six native train batches; shared warm compressed inputs. Concurrent full trainer, no training in benchmark.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = check()
    write_json(args.out, result)
    print(result['gather_wall_median_ms'], result['data_only_cuda_peak_reserved_mb'], flush=True)
