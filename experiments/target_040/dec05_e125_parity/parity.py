"""Compare the release's raw Parquet preprocessing and inference with the actual flat-data adapter."""

from unittest.mock import patch
import hashlib
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds, read_flat, rows_of_feeds
from avito_ranker.data.loader import load_split
from avito_ranker.metrics import ndcg_per_feed
from ..dec04_neural.archive_model import ArchiveRanker
from ..dec04_neural.content import RAW
from ..fdx_pilot.blend import wave_masks
from .archive import archive, save, SRC, OUT


def stats(r, wave, k, ref, trial):
    diff = np.abs(ref.astype("f8") - trial.astype("f8")).reshape(-1)
    if not np.isfinite(diff).all():
        raise ValueError(k)
    a = r.setdefault(wave, {}).setdefault(
        k, dict(elements=0, total_abs=0.0, max_abs=0.0, neq=0)
    )
    a["max_abs"] = max(a["max_abs"], float(diff.max(initial=0)))
    a["elements"] += int(len(diff))
    a["total_abs"] += float(diff.sum())
    a["neq"] += int((diff != 0).sum())


def raw_fields(st, table, rr, n, oh, storeidx, backing):
    for k, raw, flat in [
        ("feed_id", st.feed_id, table["feed_id"].to_numpy()),
        ("user_id", st.user_id, table["user_id"].to_numpy()),
        ("timestamp", st.timestamp, table["timestamp"].to_numpy()),
        ("user_embedding", st.user_emb, read_flat("val", "user_emb")),
    ]:
        if not np.array_equal(raw[storeidx], flat):
            raise ValueError(k)
        backing[k] = int(np.asarray(flat).size)
    np.testing.assert_array_equal(np.diff(st.c_off)[storeidx], n)
    np.testing.assert_array_equal(np.diff(st.h_off)[storeidx], oh)
    for field in (
        "c_item",
        "c_cat",
        "c_eidx",
        "c_y",
        "h_item",
        "h_cat",
        "h_type",
        "h_src",
        "h_eidx",
        "c_f1",
        "c_f2",
        "c_f3",
        "c_f4",
        "c_f5",
    ):
        arr = (
            st.c_f[int(field[-1]) - 1]
            if field.startswith("c_f")
            else getattr(st, field)
        )
        key = {
            "c_item": "cand_item_id",
            "c_cat": "cand_category_id",
            "c_eidx": "cand_emb_idx",
            "c_y": "cand_target",
            "h_item": "hist_item_id",
            "h_cat": "hist_category_id",
            "h_type": "hist_event_type",
            "h_src": "hist_event_source",
            "h_eidx": "hist_emb_idx",
        }.get(field, field.replace("c_f", "cand_f"))
        if field.startswith("h_"):
            take = rows_of_feeds(np.asarray(st.h_off)[storeidx], oh)
        else:
            take = rr
        expected = read_flat("val", key)
        if not np.array_equal(arr[take], expected, equal_nan=True):
            raise ValueError(field)
        backing[field] = int(expected.size)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    data, net, cfg, hashes = archive()
    root = ".cache/target040/raw/competition"
    st = data.FeedStore(
        data.flatten_split(
            root, "val", hist_cap=cfg["hist_cap"], cache=OUT / "official-flat"
        )
    )
    nr = int(read_feeds("val")["M"].sum())
    with patch(
        "avito_ranker.data.loader._inputs_on_device",
        return_value=torch.empty((nr, 0), dtype=torch.float16),
    ):
        ours = load_split("val", RAW, "cpu", 256)
    t = read_feeds("val")
    n = t["M"].to_numpy().astype("i8")
    h = t["H"].to_numpy().astype("i8")
    o = t["cand_off"].to_numpy()
    byid = np.argsort(np.asarray(st.feed_id))
    key = t["feed_id"].to_numpy()
    storeidx = byid[np.searchsorted(st.feed_id[byid], key)]
    np.testing.assert_array_equal(st.feed_id[storeidx], key)
    rawrow = rows_of_feeds(np.asarray(st.c_off)[storeidx], n)
    all_fields = {}
    raw_fields(st, t, rawrow, n, h, storeidx, all_fields)
    old = ArchiveRanker().eval()
    state = torch.load(SRC, weights_only=True, map_location="cpu")
    old.load_state_dict(state)
    org = net.build_model(0, cfg["model"]).eval()
    org.load_state_dict(old.ranker.state_dict(), strict=True)
    # Represent every chronological wave and the extremes of both history and slate length.
    waves = wave_masks(t)
    masks = {
        "fit": ~(waves["early"] | waves["late"]),
        "early": waves["early"],
        "late": waves["late"],
    }
    rep = dict(
        checkpoint=str(SRC),
        weights_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),
        archive_sources=hashes,
        full_validation_raw_arrays_equal=all_fields,
        full_feeds=len(n),
        full_candidates=int(n.sum()),
        full_history_events=int(h.sum()),
        sample={},
        numeric={},
        ranking={},
    )
    rng = np.random.default_rng(5504)
    ds = net.Feeds(st, storeidx, hist_cap=256)
    # Accumulate individual input deviations only over real tokens. Different padding values are assigned in each implementation.
    with torch.inference_mode():
        for wave, mask in masks.items():
            avail = np.flatnonzero(mask)
            sel = np.unique(
                np.r_[
                    rng.choice(avail, 80, replace=False),
                    avail[np.argsort(n[avail])[-3:]],
                    avail[np.argsort(n[avail])[:3]],
                    avail[h[avail] == 0][:3],
                    avail[h[avail] == 256][:3],
                ]
            )
            rec = {
                "feeds": len(sel),
                "candidates": int(n[sel].sum()),
                "min_history": int(h[sel].min()),
                "max_history": int(h[sel].max()),
                "max_slate": int(n[sel].max()),
            }
            rep["sample"][wave] = rec
            pair = {"old": [], "org": [], "target": [], "size": []}
            captured = {}

            def hook(net, args):
                captured["inputs"] = args[0]

            keyhook = old.ranker.register_forward_pre_hook(hook)
            for ii in ours.plan_batches(sel, 1000, 8):
                # If every history is empty the ZIP's unpadded all-empty batch crashes on h=0. Mix in a real nonempty
                # reference feed for that rare shape, then restrict comparisons to the original selected feeds.
                if h[ii].max() == 0:
                    ii = np.r_[ii, avail[h[avail] > 0][0]]
                source = net.collate([ds[int(j)] for j in ii])
                bb = ours.gather(ii)
                theirs = org(source)
                ours_pred = old(bb)
                xx = captured["inputs"]
                ownmask = bb.candidate_mask.numpy()
                rawmask = ~source["c_pad"].numpy()
                oh = bb.history_mask.numpy()
                rh = ~source["h_pad"].numpy()
                np.testing.assert_array_equal(ownmask.sum(1), rawmask.sum(1))
                np.testing.assert_array_equal(oh.sum(1), rh.sum(1))
                for k, om, rm in [
                    ("user", None, None),
                    ("c_vec", ownmask, rawmask),
                    ("c_num", ownmask, rawmask),
                    ("c_cat", ownmask, rawmask),
                    ("c_missing", ownmask, rawmask),
                    ("h_vec", oh, rh),
                    ("h_cat", oh, rh),
                    ("h_type", oh, rh),
                    ("h_src", oh, rh),
                ]:
                    a, b = xx[k].numpy(), source[k].numpy()
                    stats(
                        rep["numeric"],
                        wave,
                        k,
                        b if rm is None else b[rm],
                        a if om is None else a[om],
                    )
                density1 = org.density(source).numpy()[rawmask]
                density2 = old.ranker.density(xx).numpy()[ownmask]
                stats(
                    rep["numeric"], wave, "full_candidate_density", density1, density2
                )
                for k, v, w in [
                    ("logits", theirs, ours_pred),
                    ("aux_logits", org.aux, old.ranker.aux),
                ]:
                    stats(
                        rep["numeric"], wave, k, v.numpy()[rawmask], w.numpy()[ownmask]
                    )
                for i, feed in enumerate(ii):
                    if feed not in sel:
                        continue
                    nn = n[feed]
                    pair["old"].append(ours_pred[i, :nn].numpy())
                    pair["org"].append(theirs[i, :nn].numpy())
                    pair["target"].append(ours.targets[o[feed] : o[feed] + nn])
                    pair["size"].append(nn)
            keyhook.remove()
            ss = np.asarray(pair["size"])
            y = np.concatenate(pair["target"])
            v = {k: np.concatenate(pair[k]) for k in ("old", "org")}
            scores = {
                k: ndcg_per_feed(p, y, ss.cumsum() - ss, ss) for k, p in v.items()
            }
            rep["ranking"][wave] = dict(
                archive=float(scores["org"].mean()),
                adapter=float(scores["old"].mean()),
                mean_difference=float((scores["old"] - scores["org"]).mean()),
                differing_ndcg=int(
                    (np.abs(scores["old"] - scores["org"]) > 1e-12).sum()
                ),
            )
            print(
                wave, rep["numeric"][wave]["logits"], rep["ranking"][wave], flush=True
            )
    for wave, metrics in rep["numeric"].items():
        for k, r in metrics.items():
            r["mae"] = r.pop("total_abs") / max(1, r["elements"])
    save("parity.json", rep)


if __name__ == "__main__":
    main()
