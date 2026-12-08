"""Verify row order and organizer NDCG for a public Kaggle candidate; evaluate as a separate external source."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from experiments.target_040.validation import FIT_END, TUNE_END, organizer_scorer
from .competition import CACHE, FLAT, RAW, OUT, load
from .fit import center, metric

PUBLIC = Path(
    "/mnt/c/Users/doly2/AppData/Local/AvitoTech_ML_CUP_2026/dec04_signal_cache/kaggle-public-d512"
)
PARENTS = {
    "E155": Path(
        "/home/lockr/.codex/attachments/0921a747-a2d5-46df-91ce-72bad2ec9f53/E155.parquet"
    ),
    "E125b": Path(
        "/home/lockr/.codex/attachments/32dcb4c5-4583-4387-9a9e-e70e7c734cd4/E125b.parquet"
    ),
}
KEYS = ["feed_id", "item_id"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def order_ids(table, values):
    feed = table["feed_id"].to_numpy()
    item = table["item_id"].to_numpy()
    order = np.lexsort((item, -values, feed))
    return item[order], feed[order]


def main():
    m = json.loads((PUBLIC / "kernel-metadata.json").read_text())
    assert not m["is_private"]
    sub = pl.read_parquet(next(PUBLIC.glob("submission*.parquet")))
    valid = {}
    card = {
        "external_public_source": "https://www.kaggle.com/code/rovshanaliev/aviton2c-d512?scriptVersionId=376879607",
        "kernel_id": 148847235,
        "version_id": 376879607,
        "version_number": 5,
        "notebook_license": "Apache-2.0, verified in public notebook viewer footer. No separate file license in output metadata.",
        "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
        "neighbor_versions": "Kaggle versions 1 to 4 contain no val/test score NPYs. Author has only this public notebook under rovshanaliev and an aviton1a feature builder under alievrovshan.",
        "is_private": m["is_private"],
        "training": "Full train, 3 epochs, EMA checkpoints monitored every 1500 optimizer steps using the complete official validation. All val labels used for checkpoint selection; no val gradients.",
        "original_files": {},
        "prior_files_comparison": {},
    }
    for spl in ("val", "test"):
        fields = ["feed_id", "item_id"] + (["target"] if spl == "val" else [])
        raw = pl.concat(
            [
                pl.read_parquet(p, columns=fields).explode(fields[1:])
                for p in sorted((RAW / spl / "impressions").glob("*.parquet"))
            ]
        )
        npypath = next(PUBLIC.glob(spl + "_scores*.npy"))
        snd = np.load(npypath)
        assert (
            snd.dtype == np.float32 and len(snd) == len(raw) and np.isfinite(snd).all()
        )
        raw = raw.with_columns(pl.Series("score", snd))
        tab = pl.read_parquet(FLAT / spl / "feeds.parquet")
        n = tab["M"].to_numpy()
        keys = pl.DataFrame(
            {
                "feed_id": np.repeat(tab["feed_id"].to_numpy(), n),
                "item_id": load(spl, "cand_item_id"),
            }
        )
        aligned = keys.join(
            raw, on=KEYS, validate="1:1", how="left", maintain_order="left"
        )
        assert aligned.null_count().to_numpy().sum() == 0
        val = aligned["score"].to_numpy()
        np.save(OUT / ("public-d512-" + spl + ".npy"), val)
        valid[spl] = (tab, val)
        card["original_files"][spl] = dict(
            sha256=digest(npypath), rows=len(val), feeds=len(tab), filename=npypath.name
        )
        if spl == "val":
            target = load(spl, "cand_target")
            assert np.array_equal(target, aligned["target"].to_numpy())
            per = metric(tab, target, val)
            scorer, sha = organizer_scorer(CACHE / "baseline.zip")
            official = scorer(aligned.select("feed_id", "target", "score"))
            np.testing.assert_allclose(
                official["ndcg"], per.mean(), rtol=0, atol=1.0e-10
            )
            t = tab["timestamp"].to_numpy()
            card["validation"] = {
                "official": official,
                "early": float(per[(t > FIT_END) & (t <= TUNE_END)].mean()),
                "late": float(per[t > TUNE_END].mean()),
                "scorer_sha256": sha,
            }
            print("official", card["validation"], flush=True)
        else:
            assert raw.select(KEYS).equals(sub.select(KEYS))
            np.testing.assert_array_equal(
                raw["score"].to_numpy().view("u4"), sub["score"].to_numpy().view("u4")
            )
            card["test_npy_and_parquet_bitwise_match"] = True
            key = keys
            sorted_me, ff = order_ids(key, val)
            first = np.r_[True, ff[1:] != ff[:-1]]
            for k, par in PARENTS.items():
                parent = key.join(
                    pl.read_parquet(par),
                    on=KEYS,
                    validate="1:1",
                    how="left",
                    maintain_order="left",
                )
                assert parent.null_count().to_numpy().sum() == 0
                other, of = order_ids(key, parent["score"].to_numpy())
                assert np.array_equal(ff, of)
                card["prior_files_comparison"][k] = {
                    "both_keysets_identical": True,
                    "ordered_candidate_list_identical": bool(
                        np.array_equal(sorted_me, other)
                    ),
                    "same_first": int((sorted_me[first] == other[first]).sum()),
                    "feeds": len(tab),
                }
    tv, a = valid["val"]
    n = tv["M"].to_numpy()
    ts = tv["timestamp"].to_numpy()
    e = (ts > FIT_END) & (ts <= TUNE_END)
    l = ts > TUNE_END
    y = load("val", "cand_target")
    inc = center(a[:, None], n)[:, 0]
    er = np.repeat(e, n)
    ev = tv.filter(pl.Series(e))
    card["blends"] = {}
    for label, pat in [
        ("full_fdx", str(CACHE / "fdx-pilot-all/fdx-{split}.npy")),
        ("stack", str(CACHE / "dec04_stack/residual-{split}.npy")),
    ]:
        base = center(np.load(pat.format(split="val"))[:, None], n)[:, 0]
        screen = {
            w: float(metric(ev, y[er], base[er] * (1 - w) + inc[er] * w).mean())
            for w in (0.0, 0.05, 0.10, 0.20, 0.35, 0.5)
        }
        w = max(screen, key=screen.get)
        pred = base * (1 - w) + inc * w
        per = metric(tv, y, pred)
        ctrl = metric(tv, y, base)
        te, vte = valid["test"]
        nn = te["M"].to_numpy()
        bt = center(np.load(pat.format(split="test"))[:, None], nn)[:, 0]
        predt = bt * (1 - w) + center(vte[:, None], nn)[:, 0] * w
        np.save(OUT / ("public-d512-" + label + "-test.npy"), predt)
        np.save(OUT / ("public-d512-" + label + "-val.npy"), pred)
        card["blends"][label] = {
            "early_screen": screen,
            "selected": w,
            "all": float(per.mean()),
            "delta": float((per - ctrl).mean()),
            "late": float(per[l].mean()),
            "late_delta": float((per[l] - ctrl[l]).mean()),
        }
    card["parquet_sha256"] = digest(next(PUBLIC.glob("submission*.parquet")))
    (Path(__file__).with_name("public-d512.json")).write_text(
        json.dumps(card, indent=2) + "\n"
    )
    print(card["prior_files_comparison"], card["blends"], flush=True)


if __name__ == "__main__":
    main()
