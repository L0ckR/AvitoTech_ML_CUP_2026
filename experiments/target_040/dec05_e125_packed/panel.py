"""Pack the fixed buyer-disjoint common20 pilot and its identical cap choices on CPU."""

from dataclasses import fields, replace
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from avito_ranker.data.flatten import read_feeds
from avito_ranker.data.loader import SplitTensors
from ..fdx_pilot.large_subset import compact_subset
from ..fdx_pilot.train import training_indices, write_array
from ..dec04_neural.content import RAW
from ..dec04_native.panel import OUT as NATIVE
from ..dec05_e125_parity.archive import archive

OUT = NATIVE.parent / "dec05_e125_packed"
SEED = 512590
SIZE = 49152
EPOCHS = 5
HOST_FIELDS = {
    "feed_sizes",
    "history_lengths",
    "candidate_offsets",
    "user_ids",
    "targets",
}
CAND_FIELDS = (
    "candidate_embedding_row",
    "candidate_category",
    "candidate_numeric",
    "candidate_target",
    "candidate_position",
    "inputs",
)


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view("u1")).hexdigest()


def json_out(path, rec):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(rec, indent=2) + "\n")
    tmp.replace(path)


def choose(t):
    common = training_indices(len(t), 630242, 20261202)[:630241]
    with np.load(NATIVE.parent / "dec04_shift/density.npz") as f:
        ids, post = f["ids"], f["prandom"]
    order = np.searchsorted(common, ids)
    np.testing.assert_array_equal(common[order], ids)
    ban = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    good = ~np.isin(t["user_id"].to_numpy()[ids], ban[ban > 0])
    ids, post = ids[good], post[good]
    n = t["M"].to_numpy()[ids]
    bins = np.digitize(n, [33, 65, 129, 193]) * 4 + np.digitize(post, [0.10, 0.5, 0.9])
    count = np.bincount(bins, minlength=20)
    frac = count * SIZE / count.sum()
    quota = np.floor(frac).astype(int)
    rem = SIZE - quota.sum()
    if rem:
        quota[np.argsort(-(frac - quota), kind="stable")[:rem]] += 1
    rng = np.random.default_rng(SEED)
    rel = np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero(bins == i), n, False)
                for i, n in enumerate(quota)
            ]
        )
    )
    rec = dict(
        common=len(common),
        eligible=len(ids),
        feeds=len(rel),
        panel_fidx_sha256=digest(ids[rel].astype("<i8")),
        known_val_test_buyers=0,
        strata="raw length [1,32],[33,64],[65,128],[129,192],193+ crossed with prandom [0,.1),[.1,.5),[.5,.9),[.9,1]",
        eligible_by_stratum=count.tolist(),
        selected_by_stratum=quota.tolist(),
        seed=SEED,
    )
    return ids[rel], rec


def cap_indices(data, epoch):
    rng = np.random.default_rng(SEED + epoch + 1)
    n = data.feed_sizes.astype("i8")
    keep = n.clip(max=128)
    new_off = keep.cumsum() - keep
    # Short slates keep their original ordering. The archive uses positives followed by sampled negatives on long ones.
    pick = np.arange(keep.sum(), dtype="i4") + np.repeat(
        data.candidate_offsets - new_off, keep
    ).astype("i4")
    for f in np.flatnonzero(n > 128):
        off = data.candidate_offsets[f]
        size = n[f]
        target = data.targets[off : off + size]
        pos = np.flatnonzero(target)[:128]
        neg = np.flatnonzero(target == 0)
        chosen = np.r_[pos, rng.choice(neg, 128 - len(pos), replace=False)]
        pick[new_off[f] : new_off[f] + 128] = off + chosen
    counts = np.add.reduceat(data.targets[pick], new_off)
    if not np.all(counts > 0):
        raise ValueError("Pilot lost a positive slate")
    return pick


def load_pack(device):
    data = torch.load(
        OUT / "compact.pt", map_location="cpu", mmap=True, weights_only=True
    )
    arrays = {
        k: v.numpy() if k in HOST_FIELDS else v.to(device) for k, v in data.items()
    }
    return SplitTensors(
        name="train", device=device, view=RAW, max_history=256, **arrays
    )


def cropped(data, pick):
    n = data.feed_sizes.clip(max=128)
    off = n.cumsum() - n
    ix = torch.from_numpy(np.asarray(pick, dtype="i8")).to(data.device)
    vals = {k: getattr(data, k)[ix] for k in CAND_FIELDS}
    return replace(
        data,
        **vals,
        feed_sizes=n,
        candidate_offsets=off,
        targets=data.targets[pick],
        feed_size=torch.from_numpy(n).to(data.device),
        candidate_offset=torch.from_numpy(off).to(data.device),
    )


def make():
    OUT.mkdir(exist_ok=True, parents=True)
    t = read_feeds("train")
    ids, rec = choose(t)
    if (OUT / "panel.json").is_file():
        last = json.loads((OUT / "panel.json").read_text())
        if last["panel_fidx_sha256"] != rec["panel_fidx_sha256"]:
            raise ValueError("Pilot panel changed")
        if (
            all((OUT / f"cap-{e}.npy").is_file() for e in range(EPOCHS))
            and (OUT / "compact.pt").is_file()
        ):
            return
    torch.set_num_threads(2)
    data = compact_subset(t, ids, RAW, torch.device("cpu"), 256, scattered=True)
    write_array(OUT / "fidx.npy", ids)
    packed = {}
    for f in fields(data):
        v = getattr(data, f.name)
        if isinstance(v, np.ndarray):
            packed[f.name] = torch.from_numpy(np.array(v, copy=True))
        elif isinstance(v, torch.Tensor):
            packed[f.name] = v
    tmp = OUT / "compact.pending"
    torch.save(packed, tmp)
    tmp.replace(OUT / "compact.pt")
    rec["cap_sha256"] = []
    for e in range(EPOCHS):
        pick = cap_indices(data, e)
        write_array(OUT / f"cap-{e}.npy", pick)
        rec["cap_sha256"].append(digest(pick))
    rec["candidates_before"] = data.n_candidates
    rec["candidates_after"] = int(data.feed_sizes.clip(max=128).sum())
    rec["epochs"] = EPOCHS
    from avito_ranker.data.loader import plan_batches

    _, nn, cfg, _ = archive()
    idx = np.arange(len(ids))
    rec["current_steps"] = [len(plan_batches(data.feed_sizes, idx, 8192, 128))] * EPOCHS
    sampler = nn.TokenBatches(data.feed_sizes.clip(max=128), cfg["tokens"], seed=SEED)
    rec["archive_steps"] = [len(list(iter(sampler))) for _ in range(EPOCHS)]
    json_out(OUT / "panel.json", rec)
    json_out(Path(__file__).with_name("panel.json"), rec)
    print(rec, flush=True)


if __name__ == "__main__":
    make()
