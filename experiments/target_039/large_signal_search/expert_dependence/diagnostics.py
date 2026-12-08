"""Check the dependence estimator and characterize its errors on comparable real choices."""

import json

import numpy as np
from scipy.stats import multivariate_normal, norm, rankdata

from .evaluate import ARCHIVE, HERE, WORK, save
from .model import fit_stratum, log_copula
from ..positive_observability.browsing_passes.reverse_choice.official import hard_pairs


def simulate():
    rng = np.random.default_rng(8736)
    result = {}

    def sample(n, signal):
        y = rng.random(n) < 0.5
        x = rng.standard_normal((n, 5))
        rho = np.where(y & signal, 0.75, -0.55)
        x[:, 1] = rho * x[:, 0] + np.sqrt(1 - rho * rho) * x[:, 1]
        return x, y

    for arm, signal in (("dependence_only", True), ("null", False)):
        x, y = sample(80000, signal)
        cuts = np.zeros(len(x), "i4")
        model = fit_stratum(x, y, np.ones(len(y)), cuts, cuts, rng)
        test, labels = sample(20000, signal)
        predictions = model.score(test)
        p = labels.sum()
        n = len(labels) - p
        result[arm] = {}
        for key, values in predictions.items():
            auc = (rankdata(values)[labels].sum() - p * (p + 1) / 2) / (p * n)
            result[arm][key] = float(auc)
        ref = multivariate_normal.logpdf(test[:32], cov=model.corr1) - norm.logpdf(
            test[:32]
        ).sum(axis=1)
        np.testing.assert_allclose(ref, log_copula(test[:32], model.corr1), atol=1e-9)
    assert result["dependence_only"]["dependence"] > 0.70
    assert abs(result["null"]["dependence"] - 0.5) < 0.025
    return result


def main():
    synthetic = simulate()
    d = dict(np.load(ARCHIVE))
    b = d["b"].astype("f8")
    cat = np.load("/tmp/avito-supervised-item-identity/trajectory-choice/val/cat.npy")
    scores = dict(np.load(WORK / "scores.npz"))
    params = json.loads((HERE / "parameters.json").read_text())
    curves = json.loads((HERE / "results.json").read_text())
    waves = {}
    for wave in ("cal", "early", "late"):
        p, n = hard_pairs(d, cat, d[wave]).T
        ref = b[p] > b[n]
        record = {
            "pairs": len(p),
            "parent_correct": int(ref.sum()),
            "parent_ties": int((b[p] == b[n]).sum()),
        }
        for name, score in scores.items():
            contrast = score[p] - score[n]
            w = (
                curves["chosen"]["dependence"]
                if name in ("label_control", "independent_positive")
                else curves["chosen"][name]
            )
            # The subtracted mean is common to both candidates.
            delta = (b[p] - b[n]) + w * params["scales"][name] * contrast
            truth = delta > 0
            record[name] = {
                "raw_correct": int((contrast > 0).sum()),
                "raw_ties": int((contrast == 0).sum()),
                "blended_helped": int((truth & ~ref).sum()),
                "blended_hurt": int((~truth & ref).sum()),
                "mean_hit_minus_miss": float(contrast.mean()),
            }
        waves[wave] = record
    save("diagnostics", {"simulation_auc": synthetic, "matched_real_choices": waves})


if __name__ == "__main__":
    main()
