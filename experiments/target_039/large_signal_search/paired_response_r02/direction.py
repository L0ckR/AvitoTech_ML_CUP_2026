"""Does the student move held-out pair margins in the direction encoded by the source weights?"""

import json
import numpy as np
import polars as pl
from scipy.special import expit
from .data import HERE, WORK, write
from ..paired_response_transfer.run import load, pairs, differences, HERE as BT
from ..choice_expert.evaluate import FIT_END, TUNE_END


def corr(values, other, mass):
    cent = values - np.average(values, weights=mass)
    target = other - np.average(other, weights=mass)
    return float(
        np.average(cent * target, weights=mass)
        / np.sqrt(
            np.average(cent**2, weights=mass) * np.average(target**2, weights=mass)
        )
    )


def main():
    data, af, z = load("val")
    time = data["timestamp"].to_numpy()
    use = time > FIT_END
    k = pl.read_parquet(WORK / "keys.parquet")
    assert data.filter(pl.Series(use)).select(k.columns).cast(k.schema).equals(k)
    kindex = np.cumsum(use) - 1
    bt = json.loads((BT / "sources.json").read_text())
    results = {}
    for wave, mask in [("early", use & (time <= TUNE_END)), ("late", time > TUNE_END)]:
        sampled = pairs(data, mask, 91939)
        x = differences(data, af, z, sampled)
        ratio = np.log(
            expit(x @ np.asarray(bt["randomized"])) / expit(x @ np.asarray(bt["src"]))
        )
        pos, neg, mass, _ = sampled
        pos = kindex[pos]
        neg = kindex[neg]
        audit = {}
        for phase in ["fresh", "adapted"]:
            native = {
                arm: np.mean(
                    [
                        np.load(WORK / f"{phase}-{arm}-{s}.npy").astype(float)
                        for s in [42, 666]
                    ],
                    axis=0,
                )
                for arm in ["ordinary", "true", "shuffled"]
            }
            margins = {arm: sc[pos] - sc[neg] for arm, sc in native.items()}
            info = {}
            for arm in ["true", "shuffled"]:
                change = margins[arm] - margins["ordinary"]
                midlow, high = np.quantile(ratio, [0.1, 0.9])
                info[arm] = dict(
                    weighted_correlation_delta_margin_to_log_ratio=corr(
                        change, ratio, mass
                    ),
                    mean_margin_change=float(np.average(change, weights=mass)),
                    low_logratio_decile_avg_change=float(
                        np.average(
                            change[ratio <= midlow], weights=mass[ratio <= midlow]
                        )
                    ),
                    high_logratio_decile_avg_change=float(
                        np.average(change[ratio >= high], weights=mass[ratio >= high])
                    ),
                )
            audit[phase] = info
        results[wave] = dict(pairs=len(pos), comparisons=audit)
    write(HERE / "direction.json", results)
    print(results, flush=True)


if __name__ == "__main__":
    main()
