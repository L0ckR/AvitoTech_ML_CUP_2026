"""Describe actual endpoint positives when the observed and shuffled marks disagree."""
import numpy as np
import polars as pl

from .stage import HERE, WORK, save
from ....sequential_transducer.context_readout.fit import make_baseline
from ....target_guided_updates.evaluate import FIT_END, TUNE_END


def main():
    data, base, _, _ = make_baseline()
    d = np.load(WORK / 'donor-marks.npy', mmap_mode='r')
    q = np.load(WORK / 'recipient-marks.npy', mmap_mode='r')
    rows = pl.read_parquet(WORK / 'edges.parquet', columns=['row'])['row'].to_numpy()
    gap = d[:, 0] - d[:, 1]
    eligible = (gap > 0) & (gap <= 12) & (q[:, 6] >= 0)
    n = len(base)
    def any_link(anchor, end):
        chosen = eligible & (d[:, anchor] == q[:, 2]) & (d[:, end] == q[:, 6])
        return np.bincount(rows[chosen], minlength=n) > 0
    real, shuffled = any_link(2, 3), any_link(4, 5)
    time, target = data['t'], data['y']
    result = {}
    for name, wave in {'early': (time > FIT_END) & (time <= TUNE_END), 'late': time > TUNE_END}.items():
        report = {}
        for flag, found in {'observed_only': real & ~shuffled, 'shuffled_only': shuffled & ~real, 'both': real & shuffled}.items():
            mask = wave & found
            report[flag] = dict(candidates=int(mask.sum()), positives=int(target[mask].sum()), positive_fraction=float(target[mask].mean()))
        result[name] = report
    save(HERE / 'descriptive.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
