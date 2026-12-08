"""Audit each archived stream, seeded complete-feed permutations, and label volumes."""

import ast
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .stage import HERE, WORK, ROOT, MAN, inventory, write


def hash_file(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 20):
            sha.update(block)
    return sha.hexdigest()


def main():
    raw, _, eight, _, _ = inventory()
    npz = [np.load(WORK / "strict-parts" / f"{n:03d}-roster.npz") for n in range(512)]
    allvars = {k: np.concatenate([x[k] for x in npz]) for k in npz[0]}
    f = allvars["feed"]
    n = allvars["size"]
    k = allvars["positives"]
    h = allvars["hlen"]
    assert len(f) == len(np.unique(f))
    fields = {}
    rows = [json.loads((WORK / "strict-parts" / f"{i:03d}.json").read_text()) for i in range(512)]
    for key in rows[0]:
        if key == "crc32":
            continue
        values = [v[key] for v in rows]
        fields[key] = max(values) if key.startswith("max_") else sum(values)
    compiled = ROOT / "experiments/neural_fulltrain_20261117"
    results = json.loads((compiled / "comparison-r02/results.json").read_text())
    arch_file = Path("/tmp/avito-fulltrain/train-r02/run.py")
    src = ast.literal_eval(ast.parse(arch_file.read_text()).body[0].value)
    published = {
        (Path(row["path"]).parent.name, Path(row["path"]).name): row["sha256"] for row in results["inputs"]
    }
    runs = {}
    versions = {}
    for seed in [42, 666, 2026]:
        directory = ROOT / f"solution/history-neural-fulltrain-r02/seed-{seed}"
        report = json.loads((directory / "run.json").read_text())
        cfg = report["config"]
        assert (
            cfg["pretrain_epochs"] == 1
            and cfg["stream_pretrain"]
            and cfg["loss"] == "listnet"
            and cfg["history_limit"] == 256
        )
        for file, hsh in report["source_sha256"].items():
            assert hashlib.sha256(src[file].encode()).hexdigest() == hsh
        for file in ["pretrained.pt", "model.pt", "run.json"]:
            assert hash_file(directory / file) == published[(directory.name, file)]
        seen = report["pretraining"]["history"][0]["counts"]
        np.testing.assert_equal(seen, {"parts": 512, "feeds": len(f), "candidates": int(n.sum())})
        assert report["pretraining"]["parts"] == [p.name for p in raw]
        assert len(report["pretraining"]["prior_override_parts"]) == 8
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        permutation = rng.permutation(512)
        digest = hashlib.sha256()
        src_batch = [0, 0, 0, 0]
        steps = 0
        per_batch = []
        short_batch_feed = 0
        for ii in permutation:
            shard = npz[ii]
            key = shard["feed"]
            torch_rng = torch.Generator().manual_seed(int(rng.integers(0, 2**63 - 1)))
            loader = DataLoader(
                range(len(key)),
                batch_size=cfg["batch_size"],
                shuffle=True,
                generator=torch_rng,
                collate_fn=list,
                num_workers=0,
            )
            batch_sizes = []
            local = []
            for batch in loader:
                batch_sizes.append(len(batch))
                local.extend(batch)
            ids = np.asarray(local, "i4")
            assert np.array_equal(np.sort(ids), np.arange(len(key)))
            digest.update(key[ids].astype("<i4").tobytes())
            steps += len(batch_sizes)
            offsets = np.r_[0, np.cumsum(batch_sizes)[:-1]]
            per_batch.extend(
                zip(
                    batch_sizes,
                    np.add.reduceat(shard["size"][ids], offsets),
                    np.add.reduceat(shard["positives"][ids], offsets),
                )
            )
            short_batch_feed += sum(v for v in batch_sizes if v < cfg["batch_size"])
            src_batch[0] += len(local)
            src_batch[1] += int(shard["size"][ids].sum())
            src_batch[2] += int(shard["positives"][ids].sum())
            src_batch[3] += int(shard["hlen"][ids].sum())
        assert src_batch == [
            fields["feeds"],
            fields["candidates"],
            fields["positives"],
            fields["history_events"],
        ]
        versions = report["versions"]
        last_file = Path("/tmp/avito-fulltrain/results/train-r02") / directory.name / "pretrain-last.pt"
        checkpoint = torch.load(last_file, weights_only=True, map_location="cpu")
        weights = torch.load(directory / "pretrained.pt", weights_only=True, map_location="cpu")
        for parameter, w in checkpoint["state_dict"].items():
            assert torch.equal(w, weights["state_dict"][parameter])
        np.testing.assert_array_equal(
            checkpoint["position_bias_state"]["weight"].numpy().ravel(),
            report["pretraining"]["position_bias"],
        )
        states = checkpoint["optimizer"]["state"]
        steps_recorded = {int(v["step"].item()) for v in states.values()}
        assert len(steps_recorded) == 1
        successful = steps_recorded.pop()
        skips = steps - successful
        assert 0 < skips < 50
        matrix = np.asarray(per_batch, dtype="i8")
        batch_lower = (matrix.sum(0) - np.sort(matrix, axis=0)[-skips:].sum(0)) / matrix.sum(0)
        max_feeds = skips * cfg["batch_size"]
        univ = {}
        for label, col in [("candidates", n), ("positives", k)]:
            worst = np.partition(col, -max_feeds)[-max_feeds:].sum(dtype="i8")
            univ[label] = float(1 - worst / col.sum(dtype="i8"))
        runs[seed] = dict(
            successful_steps=successful,
            skipped_amp_batches=skips,
            optimizer_parameter_count=len(states),
            pretrain_last_sha=hash_file(last_file),
            universal_successful_coverage_lower_bound={"feeds": float(1 - max_feeds / len(f)), **univ},
            conditional_replay_lower_bound=dict(
                zip(["feeds", "candidates", "positives"], batch_lower.tolist())
            ),
            feeds=src_batch[0],
            candidate_occurrences=src_batch[1],
            positives=src_batch[2],
            history_events=src_batch[3],
            steps=steps,
            in_incomplete_final_shard_batches=short_batch_feed,
            original_model_sha=published[(directory.name, "model.pt")],
            pretrained_sha=published[(directory.name, "pretrained.pt")],
            run_sha=published[(directory.name, "run.json")],
            archived_source_sha=report["source_sha256"],
            archived_versions=versions,
            source_shard_order_sha=hashlib.sha256(permutation.astype("<i4").tobytes()).hexdigest(),
            local_replay_feed_order_sha=digest.hexdigest(),
            randomized_fit=report["protocol"]["fit_feeds"],
            selected_randomized_epochs=report["selected_epoch"],
            randomized_epochs_run=report["history"][-1]["epoch"],
            fit_end=report["protocol"]["fit_end"],
        )

    def group(m):
        return dict(
            feeds=int(m.sum()),
            candidates=int(n[m].sum()),
            positive=int(k[m].sum()),
            negatives=int(n[m].sum() - k[m].sum()),
            rows_in_structurally_nondegenerate_loss_lists=float(
                (n[m][(k[m] > 0) & (n[m] > 1)]).sum() / n[m].sum()
            ),
        )

    strata = {
        j: group(m)
        for j, m in [
            ("length_le50", n <= 50),
            ("length51_119", (n > 50) & (n < 120)),
            ("length120plus", n >= 120),
            ("k1", k == 1),
            ("k2", k == 2),
            ("k3plus", k >= 3),
            ("empty_history", h == 0),
            ("history1_128", (h > 0) & (h <= 128)),
            ("history129_255", (h > 128) & (h < 256)),
            ("history256", h == 256),
            ("anonymous", allvars["user"] == 0),
        ]
    }
    allstats = group(np.ones(len(f), bool))
    allstats.update(fields)
    allstats.update(
        unique_feeds=len(np.unique(f)),
        unique_candidate_feed_item_pairs=int(n.sum()) - fields["candidate_repeat_occurrences"],
        all_raw_file_crcs_verified=len(rows),
        date_min=int(allvars["time"].min()),
        date_max=int(allvars["time"].max()),
        single_candidate_feeds=int((n == 1).sum()),
        const_label_slates=int((n == k).sum()),
        indistinguishable_single_candidate_gradients=int(((k == 1) & (n == 1)).sum()),
        nominal_candidate_coverage=1.0,
        nominal_positive_coverage=1.0,
        nominal_negative_coverage=1.0,
        history_fraction_full_r02=1 - fields["history_beyond256"] / fields["history_events"],
        history_fraction_128=1 - fields["history_beyond128"] / fields["history_events"],
    )
    eight_totals = {
        s: sum(rows[j][s] for j in eight) for s in ["feeds", "candidates", "positives", "history_events"]
    }
    receipt = json.loads((compiled / "archive.json").read_text())
    assert receipt["all_members_crc_verified"]
    write(
        HERE / "budget.json",
        dict(
            official_archive_sha=receipt["sha256"],
            preparation_sha=hash_file(MAN),
            input_bundle_sha=hash_file(arch_file),
            local_torch=torch.__version__,
            local_numpy=np.__version__,
            runs=runs,
            full=allstats,
            by_stratum=strata,
            nominal_eight_prior_inputs=eight_totals,
        ),
    )
    print("BUDGET", allstats, flush=True)


if __name__ == "__main__":
    main()
