"""Publish the best early-selected catalog arm per reference with the supplied template."""

import json
from pathlib import Path
import numpy as np
from experiments.target_040.dec04_ensemble.mixer import layout
from experiments.target_040.dec04_readout.ridge import FLAT, digest
from experiments.target_040.fdx_pilot import blend
from .catalog import OUT


def main():
    report = {}
    for key in (
        "catalog",
        "regions",
        "fine",
        "cold",
        "market",
        "val-coverage",
        "test-coverage",
    ):
        report[key] = json.loads((OUT / (key + ".json")).read_text())
    report["experiments"] = {}
    tf, _, n, g = layout("test")
    keys = np.column_stack(
        [tf["feed_id"].to_numpy()[g], np.load(FLAT / "test/cand_item_id.npy")]
    )
    for name in ("historical", "full-fdx", "strict"):
        rows = []
        for folder in (OUT / name, OUT / "market-readout" / name):
            raw = json.loads((folder / "metrics.json").read_text())
            arm = raw["selected"]["arm"]
            for f, m in [
                ("oof-val", 1389971),
                ("temporal-val", 1389971),
                ("test", 2904806),
            ]:
                x = np.load(folder / f"{arm}-{f}.npy", mmap_mode="r")
                assert (
                    x.shape == (m,) and x.dtype == np.float32 and np.isfinite(x).all()
                )
            assert (
                digest(folder / f"{arm}-test.npy") == raw["results"][arm]["test_sha256"]
            )
            rows.append((raw["selected"]["early"], folder, raw))
        _, folder, cfg = max(rows, key=lambda a: a[0])
        arm = cfg["selected"]["arm"]
        entry = {
            "selected_on_early": cfg["selected"],
            "source_directory": str(folder),
            "catalog_eval": rows[0][2],
            "supervised_market_eval": rows[1][2],
        }
        if name in ("strict", "historical"):
            s = np.load(folder / f"{arm}-test.npy")
            entry["submission"] = blend.serialize_submission(
                OUT / f"submission-catalog-{name}.parquet", s, keys, blend.TEMPLATE
            )
        report["experiments"][name] = entry
        print(
            name,
            folder,
            arm,
            cfg["results"][arm]["temporal-late"],
            cfg["results"][arm]["oof-all"],
            flush=True,
        )
    (Path(__file__).parent / "results.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
