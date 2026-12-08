"""Export a test blend only for an explicitly accepted, provenance-checked validation run."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import polars as pl
import torch

from evaluate import write_submission
from .adapt import (
    Combined,
    GPUBlock,
    data,
    export,
    Ranker,
    HERE,
    KEYS,
    paths,
    digest,
    atomic_json,
)
from ..exact_covisits.recent.release import OUT as INCUMBENT, HERE as COV
from ..target_guided_updates.evaluate import merge, components


def accepted(path):
    evidence = json.loads(path.read_text())
    arms = evidence["arms"]
    stage = evidence["stage"]
    label = evidence["shards"]
    seeds = evidence["seeds"]
    assert set(arms) == {"hstu", "softmax", "hstu_noaux"} and stage == "adapt"
    assert (
        evidence["beats_base_and_control_both"]
        and label in (16, 128, 512)
        and len(set(seeds)) == len(seeds)
    )
    for wave in ["early", "late"]:
        for ref in ["base", "softmax_blend", "hstu_noaux_blend"]:
            c = evidence["waves"][wave]["all"]["comparisons"][f"hstu_blend_vs_{ref}"]
            assert c["delta"] > 0.0, (wave, ref)
    w = evidence["calibration"]["hstu"]["weight"]
    assert np.isfinite(w) and w > 0
    for seed in seeds:
        wt, _, tag = paths(label, "hstu", seed)
        card = json.loads((HERE / f"adapt-{label}-{tag}.json").read_text())
        assert digest(wt / f"{tag}-adapt.pt") == card["adapted_sha256"]
        assert (
            card["adapt_validation"]["sha256"]
            == evidence["source"][tag]["sha256"]
            == digest(Path(card["adapt_validation"]["path"]))
        )
    return evidence


def release(receipt, device):
    meta = accepted(receipt)
    stage = meta["stage"]
    shards = meta["shards"]
    seeds = meta["seeds"]
    weight = meta["calibration"]["hstu"]["weight"]
    base_hash = json.loads((COV / "submission.json").read_text())["sha256"]
    assert digest(INCUMBENT) == base_hash
    base = pl.read_parquet(INCUMBENT).sort(KEYS)
    d = Combined("test")
    block = GPUBlock(d, device)
    bank = torch.tensor(data.vectors("test"), device=device)
    assert base.select(KEYS).cast(d.sorted_keys.schema).equals(d.sorted_keys)
    start, size = components(base["feed_id"].to_numpy())
    normalized = []
    predcards = {}
    for seed in seeds:
        wt, _, tag = paths(shards, "hstu", seed)
        model = Ranker("hstu").to(device)
        model.load_state_dict(
            torch.load(wt / f"{tag}-{stage}.pt", map_location="cpu", weights_only=True),
            strict=True,
        )
        path = data.ROOT / "test-predictions" / str(shards) / f"{tag}-{stage}.parquet"
        info = export(model, d, block, bank, device, path)
        f = pl.read_parquet(path)
        assert f.select(KEYS).cast(d.sorted_keys.schema).equals(d.sorted_keys)
        val = f["score"].to_numpy().astype("f8")
        sd = max(meta["source"][tag]["calibration_within_slate_scale"], 1e-8)
        normalized.append(
            (val - np.repeat(np.add.reduceat(val, start) / size, size)) / sd
        )
        predcards[tag] = info
    residual = np.mean(normalized, axis=0, dtype="f8")
    add = merge(base["score"].to_numpy(), residual, weight)
    assert np.isfinite(add).all() and np.array_equal(
        base["score"].to_numpy(), merge(base["score"].to_numpy(), residual, 0)
    )
    template = data.RAW["test"] / "sample_submission.parquet"
    out = HERE / f"submission-hstu-{shards}-{'-'.join(map(str, seeds))}.parquet"
    with tempfile.NamedTemporaryFile(dir=HERE, suffix=".parquet", delete=False) as temp:
        partial = Path(temp.name)
    try:
        write_submission(
            d.sorted_keys.with_columns(pl.Series("score", add)), template, partial
        )
        back = pl.read_parquet(partial)
        expected = pl.read_parquet(template)
        assert back.schema == expected.schema and back.select(KEYS).equals(
            expected.select(KEYS)
        )
        np.testing.assert_array_equal(back.sort(KEYS)["score"].to_numpy(), add)
        partial.replace(out)
    finally:
        if partial.exists():
            partial.unlink()
    atomic_json(
        out.with_suffix(".json"),
        dict(
            file=str(out),
            sha256=digest(out),
            validation_receipt_sha256=digest(receipt),
            reference_public=0.3727161009,
            reference_sha256=base_hash,
            predictions=predcards,
            weight=weight,
            submitted=False,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--accepted-evaluation", type=Path, required=True)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(2)
    release(args.accepted_evaluation, torch.device(args.device))
