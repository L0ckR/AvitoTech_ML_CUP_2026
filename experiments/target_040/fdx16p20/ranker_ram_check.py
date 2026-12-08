"""Verify the opt-in RAM layout on native padded batches drawn from real train rows."""
import argparse
from dataclasses import fields
import hashlib
import os
from pathlib import Path
import resource
import statistics
import time
from unittest.mock import patch

import numpy as np
import torch
from avito_ranker.features.names import ENCODER_INPUTS
from avito_ranker.model.inputs import InputView
from avito_ranker.paths import recipe_dir
from avito_ranker.training.train import TrainingRecipe, read_exploration_probability

from neural_prepare import write_json
from . import ranker_data


class BlockView:
    """Map original candidate rows into the small contiguous part packed for verification."""
    def __init__(self, base, lo, hi):
        self.base, self.lo, self.hi = base, lo, hi

    def __getitem__(self, index):
        if index.min() < self.lo or index.max() >= self.hi:
            raise ValueError('The batch exceeds the checked contiguous block')
        return self.base[index - self.lo]


def io_counters():
    io = dict(line.split(': ', 1) for line in Path('/proc/self/io').read_text().splitlines())
    return np.array([int(io['read_bytes']), resource.getrusage(resource.RUSAGE_SELF).ru_majflt], dtype=np.int64)


def check():
    view = InputView(tuple(c for c in TrainingRecipe.read(recipe_dir() / 'student_wide.toml').model.view.columns
                           if c.file not in ENCODER_INPUTS))
    if len(view.columns) != 28:
        raise ValueError('Expected the 28-column full FDX training recipe')
    with patch.dict(os.environ, AVITO_RANKER_RAM_INPUTS='0'):
        data = ranker_data.host_split('train', view, 'cpu', 256, resident=False)
    old = data.inputs
    if not isinstance(old, ranker_data.HostColumns):
        raise ValueError('The default data path already uses a packed ranker')
    data.set_domain_mix(read_exploration_probability(data.feed_sizes))
    arrays = {c.file: a for c, a in zip(view.columns, old.arrays, strict=True)}
    if any(array.dtype != np.float32 for array in arrays.values()):
        raise ValueError('The released 28 input files must be float32')
    timings = {'old_dense': [], 'packed_dense': [], 'old_batch': [], 'packed_batch': []}
    io = {key: np.zeros(2, dtype=np.int64) for key in ('slice_pack', 'old_dense', 'packed_dense')}
    compared, sample_sizes, digest = set(), [], hashlib.sha256()
    for start in [0, data.n_feeds // 2, data.n_feeds - 1024]:
        feeds = np.arange(start, start + 1024)
        lo = int(data.candidate_offsets[feeds[0]])
        hi = int(data.candidate_offsets[feeds[-1]] + data.feed_sizes[feeds[-1]])
        counters = io_counters()
        with patch.dict(os.environ, AVITO_RANKER_RAM_INPUTS='1'), patch.object(
                ranker_data, 'load_input', side_effect=lambda split, name: arrays[name][lo:hi]):
            packed = ranker_data.input_columns('train', view.columns, torch.device('cpu'))
        io['slice_pack'] += io_counters() - counters
        if packed.values.shape != (hi - lo, 28) or packed.values.dtype != np.float16:
            raise ValueError('Invalid packed dtype or dimensions')
        provider = BlockView(packed, lo, hi)
        plan = data.plan_batches(feeds, 8192, 128, True, np.random.default_rng(951))
        # Vary sizes and history lengths and include padded duplicate row indices.
        for batch_ids in (plan[0], plan[len(plan) // 2], plan[-1]):
            data.inputs = old
            expected = data.gather(batch_ids, with_positions=True)
            data.inputs = provider
            observed = data.gather(batch_ids, with_positions=True)
            for field in fields(expected):
                a, b = getattr(expected, field.name), getattr(observed, field.name)
                if a is None:
                    assert b is None
                    continue
                assert a.shape == b.shape and a.dtype == b.dtype, field.name
                assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), field.name
                compared.add(field.name)
            idx = expected.candidate_row
            before, after = old[idx], packed[idx-lo]
            assert before.dtype == after.dtype == torch.float16
            assert torch.equal(before.contiguous().view(torch.uint8), after.contiguous().view(torch.uint8))
            digest.update(after.contiguous().numpy().tobytes())
            sample_sizes.append({'feeds': int(len(batch_ids)), 'padded_candidates': idx.numel(),
                                 'history_width': expected.history_mask.shape[1]})
            for _ in range(3):
                for name, layer, dense_idx in [('old', old, idx), ('packed', packed, idx-lo)]:
                    counters = io_counters()
                    then = time.perf_counter()
                    layer[dense_idx]
                    timings[name + '_dense'].append(time.perf_counter() - then)
                    io[name + '_dense'] += io_counters() - counters
                for name, layer in [('packed', provider), ('old', old)]:
                    data.inputs = layer
                    then = time.perf_counter()
                    data.gather(batch_ids, with_positions=True)
                    timings[name + '_batch'].append(time.perf_counter() - then)
    return dict(train_feeds=data.n_feeds, train_candidates=data.n_candidates,
                full_packed_bytes=int(data.n_candidates * len(view.columns) * 2), stored_dtype='float16',
                source_numeric_dtype='float32', item_embedding_dtype=str(data.item_table.values.dtype),
                columns=[c.file for c in view.columns], sample_batches=sample_sizes,
                byte_identical_batch_fields=sorted(compared), packed_inputs_sample_sha256=digest.hexdigest(),
                cpu_warm_median_ms={key: 1000 * statistics.median(values) for key, values in timings.items()},
                observed_io={key: dict(read_bytes=int(v[0]), major_faults=int(v[1])) for key, v in io.items()},
                dense_file_backings_per_gather={'old': len(arrays), 'packed': 0},
                timing_scope='Warm CPU gather on slices in three train windows. No GPU or training timing.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = check()
    write_json(args.out, result)
    print(result['cpu_warm_median_ms'], flush=True)
