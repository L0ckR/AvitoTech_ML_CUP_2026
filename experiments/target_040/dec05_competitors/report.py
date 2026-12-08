"""Consolidate the predeclared arms; compare the source-only calibration to frozen ensembles."""

from pathlib import Path
import json
import numpy as np
from .. import validation
from ..dec04_ensemble.mixer import layout
from ..dec04_readout.ridge import bootstrap, score
from ..dec04_signal.competition import load
from .graph import OUT
from .transfer import BASES

DEST = Path(__file__).with_name("results.json")


def main():
    report = {
        "scorer": "official full NDCG, verified feed keys and candidate labels",
        "design": "Buyer-group outer folds for each new readout; 7492 earlier feeds fit, 2052 buyer-disjoint early feeds select alpha/ridge, 4811 later feeds checked. Prior E125 epoch and native epoch for main pair selected earlier on same 2069; native_fixed uses fixed native SWA and fixed E125 final.",
        "graph": json.loads((OUT / "graph.json").read_text()),
        "arms": {},
    }
    tab, _, n, _ = layout("val")
    y = load("val", "cand_target")
    u, fi, t = (tab[k].to_numpy() for k in ("user_id", "feed_id", "timestamp"))
    report["label_oracles"] = json.loads((OUT / "diagnostics.json").read_text())
    for mode in ("full", "ep2", "native", "native_fixed"):
        folder = OUT / mode
        m = folder / "metrics.json"
        if not m.exists():
            continue
        r = json.loads(m.read_text())
        arm = {
            "official_sha256": r["scorer"],
            "heads": r["arms"],
            "readout_vs_previous": {},
        }
        key = mode if mode != "native_fixed" else "native"
        base_name, base_dir, files = BASES[key]
        for wave, stage, ix, mask in (
            ("all", "oof", 0, np.full(len(n), True)),
            (
                "early",
                "temporal",
                1,
                (t > validation.FIT_END) & (t <= validation.TUNE_END),
            ),
            ("late", "temporal", 1, t > validation.TUNE_END),
        ):
            base = score(n, y, np.load(base_dir / f"{files[ix]}.npy"))[mask]
            current = score(n, y, np.load(folder / f"control-{stage}-val.npy"))[mask]
            np.testing.assert_allclose(
                current.mean(),
                r["arms"]["control"][wave]["ndcg"],
                atol=1.0e-10,
                rtol=0.0,
            )
            d = current - base
            arm["readout_vs_previous"][wave] = dict(
                base=base_name,
                original=float(base.mean()),
                current=float(current.mean()),
                delta=float(d.mean()),
                ci95=bootstrap(d, u[mask], fi[mask], 33007),
            )
        for name in ("transfer", "repeated", "cohort", "swap"):
            p = folder / f"{name}.json"
            if p.exists():
                arm[name] = json.loads(p.read_text())
        report["arms"][mode] = arm
    tmp = DEST.with_suffix(".partial.json")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(DEST)
    for name, r in report["arms"].items():
        print(
            name,
            {
                k: (w["original"], w["current"], w["delta"], w["ci95"])
                for k, w in r["readout_vs_previous"].items()
            },
        )


if __name__ == "__main__":
    main()
