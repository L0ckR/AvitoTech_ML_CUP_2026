"""Small correctness checks only; this does not run the H2 training study."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

for parent in Path(__file__).resolve().parents:
    if (parent / "neural_model.py").exists():
        sys.path.insert(0, str(parent))
        break

import numpy as np
import polars as pl
import torch

from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker, ranking_loss
from history_status import HistoryOverlay, StatusHistoryRanker, build_lookup
from run import equal_rank_ensemble, paired_table


def model_checks():
    params = {"feature_count": 3, "history_limit": 4, "width": 16, "layers": 1, "dropout": 0.2}
    torch.manual_seed(23)
    base = HistoryRanker(**params)
    after_base = torch.get_rng_state().clone()
    torch.manual_seed(23)
    augmented = StatusHistoryRanker(**params)
    assert torch.equal(after_base, torch.get_rng_state()), "Status constructor consumed RNG"
    augmented.load_initial(base.state_dict())
    batch = {"candidate_embeddings": torch.randn(2, 3, 128), "candidate_features": torch.randn(2, 3, 3),
             "candidate_category": torch.tensor([[1, 2, 1], [2, 1, 0]]),
             "candidate_padding": torch.tensor([[False, False, False], [False, False, True]]),
             "user_embedding": torch.randn(2, 128), "history_embeddings": torch.randn(2, 3, 128),
             "history_category": torch.tensor([[1, 2, 0], [0, 0, 0]]),
             "history_type": torch.tensor([[1, 2, 0], [0, 0, 0]]),
             "history_source": torch.tensor([[1, 3, 0], [0, 0, 0]]),
             "history_padding": torch.tensor([[False, False, True], [True, True, True]]),
             "history_status": torch.tensor([[0, 1, 2], [2, 1, 0]])}
    base.eval(); augmented.eval()
    with torch.no_grad():
        assert torch.equal(base(batch), augmented(batch)), "Zero-status initialization changed predictions"
        augmented.history_status.weight[1:].fill_(0.3)
        first = augmented(batch)
        batch["history_status"][batch["history_padding"]] = 2
        assert torch.equal(first, augmented(batch)), "Padding status changed predictions"
    # With all statuses known, constructor and dropout streams must match exactly.
    augmented.history_status.weight.data.zero_()
    batch["history_status"].zero_()
    base.train(); augmented.train()
    torch.manual_seed(78); a = base(batch); rng_a = torch.get_rng_state().clone()
    torch.manual_seed(78); b = augmented(batch); rng_b = torch.get_rng_state().clone()
    assert torch.equal(a, b) and torch.equal(rng_a, rng_b), "Paired dropout stream differs"
    target = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    ranking_loss(b, target, batch["candidate_padding"], kind="listnet").backward()
    assert not augmented.history_status.weight.grad.any(), "Known-reference status received a gradient"
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in augmented.parameters())
    augmented.zero_grad()
    batch["history_status"][0, :2] = torch.tensor([1, 2])
    ranking_loss(augmented(batch), target, batch["candidate_padding"], kind="listnet").backward()
    assert not augmented.history_status.weight.grad[0].any()
    assert augmented.history_status.weight.grad[1:].abs().sum() > 0, "New status parameters are disconnected"


def data_checks(directory):
    train, val = directory / "train", directory / "val"
    for root in (train, val):
        (root / "impressions").mkdir(parents=True)
        (root / "item_embeddings").mkdir()
        vectors = np.arange(8 * 128, dtype=np.int16).astype(np.int8).reshape(8, 128)
        vectors[3] = 0
        vectors.tofile(root / "item_embeddings/data.memmap")
        (root / "item_embeddings/data.meta").write_text(json.dumps({"shape": [8, 128], "dtype": "int8"}))
    rows = [dict(timestamp=100, item_id=[101, 102, 100, 0], item_id__embedding_idx=[2, 3, 0, 4],
                 history__item_id=[105, 103], history__item_id__embedding_idx=[6, -1]),
            dict(timestamp=101, item_id=[101, 100], item_id__embedding_idx=[2, 1],
                 history__item_id=[105], history__item_id__embedding_idx=[6])]
    for index, row in enumerate(rows):
        pl.DataFrame([row]).write_parquet(train / f"impressions/part-{index:05d}-test.parquet")
    val_rows = []
    for index in range(2):
        ids, embedding = ([100, 101, 102, 0, 105], [-1, -1, -1, -1, 0]) if index == 0 else ([], [])
        row = dict(feed_id=20 + index, timestamp=200 + index, user_id=0, item_id=[200, 201],
                   category_id=[1, 2], item_id__embedding_idx=[0, 1], user_embedding=[1] * 128,
                   history__item_id=ids, history__item_id__embedding_idx=embedding,
                   history__category_id=[1] * len(ids), history__event_type=[1] * len(ids), history__event_source=[1] * len(ids))
        row.update({f"f{number}": [0.1, 0.2] for number in range(1, 6)})
        val_rows.append(row)
    pl.DataFrame(val_rows).write_parquet(val / "impressions/part-00000-test.parquet")
    lookup, report = build_lookup(train, (val,), 256, directory / "lookup", expected_parts=2)
    assert lookup["item_ids"].tolist() == [101]
    assert report["excluded_conflicting_ids"] == report["excluded_zero_vectors"] == 1
    base = FeedData(val, history_limit=256)
    before_history, before_features = base.history_items.clone(), base.features.clone()
    control, recovered = HistoryOverlay(base, val, lookup, False), HistoryOverlay(base, val, lookup, True)
    assert recovered[0]["history_status"].tolist() == [1, 2, 1, 1, 0]
    assert control[0]["history_status"].tolist() == [1, 1, 1, 1, 0]
    assert torch.equal(recovered[0]["history_embeddings"][1], torch.tensor(lookup["vectors"][0]).float())
    assert torch.equal(recovered[0]["history_embeddings"][4], base[0]["history_embeddings"][4])
    assert torch.equal(before_history, base.history_items) and torch.equal(before_features, base.features)
    assert len(recovered[-1]["history_status"]) == 0
    batch = collate_feeds([recovered[0], recovered[1]])
    assert batch["history_padding"][1].all()
    pl.DataFrame([dict(rows[1], timestamp=200)]).write_parquet(train / "impressions/part-00001-test.parquet")
    try:
        build_lookup(train, (val,), 256, directory / "future-rejected", expected_parts=2)
    except ValueError:
        pass
    else:
        raise AssertionError("Future recovery source accepted")


def comparison_checks():
    base = pl.DataFrame({"feed_id": [1, 1, 2, 2], "item_id": [11, 12, 21, 22],
                         "target": [1, 0, 0, 1], "tuning": [True, True, False, False], "score": [2., 1., 1., 2.]})
    ensemble = equal_rank_ensemble([base, base.reverse()])
    metadata = pl.DataFrame({"feed_id": [1, 2], "user_id": [0, 0]})
    paired = paired_table(ensemble, ensemble, ensemble, metadata)
    assert paired["user_cluster"].to_list() == [-2, -3]
    assert paired["control_ndcg"].to_list() == [1., 1.]
    assert paired["h2_ndcg"].equals(paired["main_ndcg"])


def campaign_guard_check(directory):
    main = directory / "main"
    (main / "seed-666").mkdir(parents=True)
    (main / "campaign.json").write_text(json.dumps({"state": "running", "seeds": [666, 42, 2026]}))
    (main / "seed-666/run.json").write_text(json.dumps({"state": "completed", "pretraining": {"parts": list(range(512))}}))
    options = [sys.executable, str(Path(__file__).with_name("run.py")), "--main-root", str(main)]
    for name in ("train-raw", "val-raw", "test-raw", "val-features", "test-features", "prior-table", "template"):
        options.extend(["--" + name, str(directory / "unused")])
    output = directory / "must-not-train"
    options.extend(["--output", str(output), "--device", "cpu"])
    result = subprocess.run(options, capture_output=True, text=True)
    assert result.returncode and "only after the full main campaign has completed" in result.stderr
    assert not output.exists(), "A running main campaign must block H2 before output/model setup"


if __name__ == "__main__":
    torch.set_num_threads(2)
    model_checks()
    with TemporaryDirectory(prefix="avito-h2-check-", dir="/tmp") as temporary:
        data_checks(Path(temporary))
        campaign_guard_check(Path(temporary))
    comparison_checks()
    print(json.dumps({"state": "passed", "training_study_started": False,
                      "checks": ["constructor RNG parity", "zero-status prediction parity", "dropout RNG parity",
                                 "known-reference zero gradient", "padding invariance", "conflicting and zero vector exclusion",
                                 "past-only mapping", "known vectors preserved", "shared tensors unchanged", "empty histories",
                                 "paired NDCG and anonymous-user clusters", "main-completion training guard"]}))
