"""Build the 81 source features blockwise, reusing verified rows from the global cache."""

import json
import re
import numpy as np
import polars as pl
from avito_ranker.data.flatten import read_item_embeddings, rows_of_feeds
from ..dec04_exposure import matrix
from ..dec05_e125_packed.panel import digest, json_out
from ..dec05_global_panel.panel import GLOBAL, STORE


def run(out, arms):
    folder = out / "raw/train"
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "info.json").exists():
        return
    tab = pl.read_parquet(matrix.FLAT / "train/feeds.parquet")
    co, n, ho, h = (tab[k].to_numpy() for k in ("cand_off", "M", "hist_off", "H"))
    full = np.union1d(*arms.values())
    starts = np.r_[0, np.cumsum(n[full], dtype="i8")]
    features = json.loads((STORE / "train/info.json").read_text())["features"]
    last = json.loads((matrix.BLOCKS / "train/complete-1539.json").read_text())["names"]
    assert features == [last[i] for i in matrix.CONTEXT] + matrix.SEMANTIC
    path = folder / "x.work.npy"
    checkpoint = folder / "raw-checkpoint.json"
    shape = (int(starts[-1]), len(features))
    previous = folder / "x.npy"
    if previous.exists() and not path.exists():
        previous.replace(path)
    has_previous_rows = path.exists()
    if has_previous_rows:
        x = np.lib.format.open_memmap(path, mode="r+")
        assert x.shape == shape and x.dtype == np.dtype("f2")
    else:
        x = np.lib.format.open_memmap(path, mode="w+", dtype="f2", shape=shape)
    resume = 0
    if has_previous_rows and checkpoint.exists():
        c = json.loads(checkpoint.read_text())
        assert c["fidx_sha256"] == digest(full)
        resume = c["completed_feeds"]
    with np.load(STORE / "train/roster.npz") as z:
        old = z["ids"]
        oo = z["starts"]
    known = np.load(STORE / "train/x.npy", mmap_mode="r")
    matches = np.isin(full, old)
    ia = np.searchsorted(old, full).clip(max=len(old) - 1)
    if has_previous_rows and not checkpoint.exists() and (out / "run.log").exists():
        lines = (out / "run.log").read_text(errors="replace")
        hits = re.findall(r"^train (\d+) / 131072$", lines, flags=re.MULTILINE)
        if hits:
            # The legacy extractor emitted this message only after writing every row through the end of the block.
            q = int(hits[-1])
            assert 0 < q <= len(full) and (
                q == len(full) or full[q - 1] // 2048 != full[q] // 2048
            )
            sample = np.flatnonzero(matches[:q])
            check = sample[np.linspace(0, len(sample) - 1, 65, dtype="i8")]
            oi = ia[check]
            np.testing.assert_array_equal(
                x[rows_of_feeds(starts[check], n[full[check]])],
                known[rows_of_feeds(oo[oi], np.diff(oo)[oi])],
            )
            resume = q

    def flat(name):
        return np.load(matrix.FLAT / "train" / f"{name}.npy", mmap_mode="r")

    ci, cc, hi, hc, et, us = (
        flat(name)
        for name in (
            "cand_emb_idx",
            "cand_category_id",
            "hist_emb_idx",
            "hist_category_id",
            "hist_event_type",
            "user_emb",
        )
    )
    bank = read_item_embeddings("train")
    blocks = full // 2048
    print(
        "raw resume",
        resume,
        "of",
        len(full),
        "with",
        int(matches.sum()),
        "cached feeds",
        flush=True,
    )
    fp = digest(full)
    for block in np.unique(blocks[resume:]):
        left, right = np.searchsorted(blocks, [block, block + 1])
        ix = np.arange(max(left, resume), right)
        uncached = ix[~matches[ix]]
        local = ix[matches[ix]]
        if len(local):
            prev = ia[local]
            np.testing.assert_array_equal(old[prev], full[local])
            br = rows_of_feeds(starts[local], n[full[local]])
            x[br] = known[rows_of_feeds(oo[prev], n[full[local]])]
        if len(uncached):
            with np.load(matrix.BLOCKS / "train" / f"{block:04d}.npz") as raw:
                ctx = raw["features"]
            for k in uncached:
                f = full[k]
                dst = slice(starts[k], starts[k + 1])
                sl = slice(co[f], co[f] + n[f])
                sr = slice(ho[f], ho[f] + h[f])
                c = ci[sl]
                hist = hi[sr]
                j = co[f] - co[block * 2048]
                x[dst, : len(matrix.CONTEXT)] = ctx[j : j + n[f], matrix.CONTEXT]
                x[dst, len(matrix.CONTEXT) :] = matrix.vector_features(
                    bank[np.maximum(c, 0)].astype("f4"),
                    bank[np.maximum(hist, 0)].astype("f4"),
                    us[f].astype("f4"),
                    et[sr],
                    hc[sr],
                    cc[sl],
                    c >= 0,
                    hist >= 0,
                )
        if block % 64 == 0 or right == len(full):
            x.flush()
            json_out(checkpoint, dict(fidx_sha256=fp, completed_feeds=int(right)))
            print("raw completion", right, len(full), flush=True)
    del x
    path.replace(previous)
    labels = np.empty(int(starts[-1]), "u1")
    p = np.empty_like(labels, dtype="i2")
    yraw, positions = flat("cand_target"), flat("cand_pos")
    for i in range(0, len(full), 1024):
        fs = full[i : i + 1024]
        rows = rows_of_feeds(co[fs], n[fs])
        s = slice(starts[i], starts[i + len(fs)])
        labels[s] = yraw[rows]
        p[s] = positions[rows]
    with np.load(GLOBAL) as z:
        prop = z["prob"][np.searchsorted(z["roster"], full)]
    np.savez(
        folder / "roster.npz",
        ids=full,
        starts=starts,
        labels=labels,
        positions=p,
        p=prop,
        **{a: np.isin(full, ids) for a, ids in arms.items()},
    )
    json_out(
        folder / "info.json",
        dict(
            feeds=len(full),
            rows=int(starts[-1]),
            features=features,
            selected_fidx_sha256=fp,
            cache_overlap=int(matches.sum()),
            valid_old_extraction_prefix=resume,
        ),
    )
