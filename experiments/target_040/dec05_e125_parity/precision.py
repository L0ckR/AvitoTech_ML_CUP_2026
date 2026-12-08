"""Re-score all validation slates in archive FP32 using a capped low-memory inference process."""

import time
from types import SimpleNamespace
import numpy as np
import torch
from avito_ranker.metrics import ndcg_per_feed
from ..fdx_pilot import blend, verify
from ..fdx_pilot.train import write_array
from ..dec04_stack import scores
from .archive import archive, save, SRC, OUT


def main():
    data, net, cfg, hashes = archive()
    device = torch.device("cuda")
    free, total = torch.cuda.mem_get_info()
    limit = int(1.4 * 1024**3)
    if free < limit + 2 * 1024**3:
        raise RuntimeError("Insufficient memory headroom for short FP32 inference")
    torch.cuda.set_per_process_memory_fraction(limit / total)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    st = data.FeedStore(
        data.flatten_split(
            ".cache/target040/raw/competition",
            "val",
            hist_cap=256,
            cache=OUT / "official-flat",
        )
    )
    model = net.build_model(0, cfg["model"]).to(device).eval()
    state = torch.load(SRC, weights_only=True, map_location="cpu")
    model.load_state_dict({k.removeprefix("ranker."): v for k, v in state.items()})
    frame, group, keys = blend.load_split(blend.FLAT, "val", scores.ALIGN["val"])
    labels = verify.validation_frame(
        SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), frame, group, keys
    )
    sizes = frame["M"].to_numpy().astype("i8")
    uid, feed = frame["user_id"].to_numpy(), frame["feed_id"].to_numpy()
    ids = np.argsort(np.asarray(st.feed_id))
    idx = ids[np.searchsorted(st.feed_id[ids], feed)]
    ds = net.Feeds(st, idx, hist_cap=256)
    raw = np.full(st.meta["n_cand"], np.nan, "f4")
    start = time.monotonic()
    with torch.inference_mode():
        # Preserve every candidate and history event. The small token cap is only a memory limit.
        for j, nn in enumerate(net.TokenBatches(ds.lens, 1400, shuffle=False)):
            b = net.collate([ds[i] for i in nn])
            dev = net._to(b, device)
            out = model(dev)[~dev["c_pad"]].float().cpu().numpy()
            raw[b["rows"]] = out
            if (j + 1) % 350 == 0:
                print(
                    j + 1,
                    "batches",
                    round(time.monotonic() - start, 1),
                    "sec",
                    flush=True,
                )
    offsets = sizes.cumsum() - sizes
    take = np.arange(len(raw)) + np.repeat(st.c_off[idx] - offsets, sizes)
    values = raw[take]
    if not np.isfinite(values).all():
        raise ValueError("Missing score")
    np.testing.assert_array_equal(keys[:, 1], st.c_item[take])
    write_array(OUT / "archive-fp32-val.npy", values)
    baseline = np.load(".cache/target040/dec04_neural/e125-checkpoints/source-val.npy")
    masks = {
        k: v
        for k, v in blend.wave_masks(frame).items()
        if k in ("all", "early", "late")
    }

    def organ(v):
        return scores.official_report(labels, v, frame, group, masks)

    a, sig = organ(values)
    b, _ = organ(baseline)
    by = [
        ndcg_per_feed(x, labels["target"].to_numpy(), offsets, sizes)
        for x in (values, baseline)
    ]
    paired = {
        k: blend.pair(by[0][m], by[1][m], uid[m], feed[m]) for k, m in masks.items()
    }
    for k, m in masks.items():
        np.testing.assert_allclose(by[0][m].mean(), a[k], atol=2e-10, rtol=0)
    record = dict(
        archive_fp32=a,
        stored_native_bf16=b,
        paired=paired,
        mean_absolute_logit_difference=float(np.abs(baseline - values).mean()),
        max_absolute_logit_difference=float(np.abs(baseline - values).max()),
        input_shape=len(values),
        free_at_start=int(free),
        allocator_limit=limit,
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        scorer=sig,
        elapsed=round(time.monotonic() - start, 2),
    )
    save("precision.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    main()
