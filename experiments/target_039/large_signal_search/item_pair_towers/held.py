"""Test chronological order matching on untouched purchasers, explicitly tracking exact unseen listing IDs."""

import argparse
import json
import numpy as np
from .data import WORK, HERE, RAW_TRAIN, embeddings
from .evaluate import load_model
from .train import project, unit

SAMPLE = 2048
CELLS = [
    "all",
    "same_purchaser",
    "different_purchasers",
    "both_destination_ids_new",
    "four_ids_new",
    "same_purchaser_four_ids_new",
]


def catalog_seen(nshards):
    cache = WORK / f"source-seen-id-{nshards}.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    index = np.load(WORK / "idx-to-id.npy", mmap_mode="r")
    assert json.loads((HERE / "catalog.json").read_text())["ambiguous_indices"] == 0
    reachable = np.zeros(len(index), bool)
    for j in range(nshards):
        idx = np.load(WORK / f"train/{j:03}.npy", mmap_mode="r")[:, :4]
        reachable[idx.ravel()] = True
    actual = index[reachable]
    assert actual.min() > 0
    seen = np.zeros(int(index.max()) + 1, bool)
    seen[actual] = True
    np.save(cache, seen)
    return seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    direction = args.tag.startswith("direction")
    neural = args.tag.startswith(("neural", "direction"))
    if neural:
        import torch

        torch.set_num_threads(2)
    seen = catalog_seen(int(args.tag[5:]) if args.tag.startswith("pilot") else 512)
    idxid = np.load(WORK / "idx-to-id.npy", mmap_mode="r")
    table = embeddings(RAW_TRAIN)
    names = ("raw", "real", "sham")
    model = {k: load_model(args.tag, k, args.device) for k in names}
    totals = {cell: [0, np.zeros(len(names))] for cell in CELLS}
    arrows = {cell: [0, np.zeros(len(names))] for cell in CELLS}
    for j in range(512):
        # Rows first shuffled in full before any model training, independent of scores.
        rows = np.load(WORK / f"hold/{j:03}.npy", mmap_mode="r")[:SAMPLE]
        good = rows[:, 4].astype(bool)
        ix = rows[:, :4]
        realid = idxid[ix]
        assert (realid > 0).all()
        cold = ~seen[realid]
        v = table[ix]
        u = unit(v)
        valid = (v != 0).any(axis=2).all(axis=1)
        v, u = v[valid], u[valid]
        good = good[valid]
        cold = cold[valid]
        pred = []
        arrow = []
        for k in names:
            if k == "raw":
                margin = (
                    np.zeros(len(v), "f4")
                    if direction
                    else ((u[:, 0] - u[:, 2]) * (u[:, 1] - u[:, 3])).sum(1)
                )
                one = np.zeros((len(v), 2), "f4")
            elif neural:
                import torch

                with torch.no_grad():
                    rows = torch.from_numpy(v).to(args.device)
                    if direction:
                        vec = rows.reshape(-1, 128)
                        src = model[k].encode(vec, 0).reshape(len(v), 4, 64)
                        dst = model[k].encode(vec, 1).reshape(len(v), 4, 64)
                        fw = ((src[:, 0] - src[:, 2]) * (dst[:, 1] - dst[:, 3])).sum(-1)
                        rev = ((src[:, 1] - src[:, 3]) * (dst[:, 0] - dst[:, 2])).sum(
                            -1
                        )
                        margin = (fw - rev).cpu().numpy()
                        one = (
                            torch.stack(
                                [
                                    (
                                        (src[:, t] * dst[:, t + 1])
                                        - (src[:, t + 1] * dst[:, t])
                                    ).sum(-1)
                                    for t in (0, 2)
                                ],
                                dim=1,
                            )
                            .cpu()
                            .numpy()
                        )
                    else:
                        margin = model[k].difference(rows).cpu().numpy()
            else:
                a, b, c, d = (
                    project(u[:, t], model[k], k, "x" if t % 2 == 0 else "y")
                    for t in range(4)
                )
                margin = ((a - c) * (b - d)).sum(1)
            pred.append((margin > 0) + 0.5 * (margin == 0))
            if direction:
                arrow.append(((one > 0) + 0.5 * (one == 0)).mean(1))
        acc = np.stack(pred, axis=1)
        bins = (
            np.ones(len(v), bool),
            good,
            ~good,
            cold[:, 1] & cold[:, 3],
            cold.all(1),
            good & cold.all(1),
        )
        for ix, mask in zip(CELLS, bins):
            totals[ix][0] += int(mask.sum())
            totals[ix][1] += acc[mask].sum(0)
            if direction:
                arrows[ix][0] += int(mask.sum())
                arrows[ix][1] += np.column_stack(arrow)[mask].sum(0)
    out = {
        k: {"quartets": n, **{m: float(a / n) for m, a in zip(names, v)}}
        for k, (n, v) in totals.items()
        if n
    }
    if direction:
        out["single_arrow_accuracy"] = {
            k: {"quartets": n, **{m: float(a / n) for m, a in zip(names, v)}}
            for k, (n, v) in arrows.items()
            if n
        }
    (HERE / f"{args.tag}-held.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    print(out, flush=True)


if __name__ == "__main__":
    main()
