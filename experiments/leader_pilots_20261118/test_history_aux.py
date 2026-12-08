"""CPU checks for history-only contrasts and isolated dropout; no training steps."""

import argparse
import json
from pathlib import Path
import unittest

import torch
from neural_data import FeedData, collate_feeds
from neural_model import HistoryRanker
from history_aux import history_aux_loss


def feed(length=66):
    g = torch.Generator().manual_seed(813)
    row = {
        "history_embeddings": torch.randint(-10, 11, (length, 8), generator=g).float()
    }
    for key in ("category", "type", "source"):
        row["history_" + key] = torch.ones(length, dtype=torch.long)
    row.update(
        user_embedding=torch.rand(8),
        candidate_embeddings=torch.rand(3, 8),
        candidate_features=torch.rand(3, 2),
        candidate_category=torch.ones(3, dtype=torch.long),
    )
    return row


class HistoryAuxTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(813)
        self.model = HistoryRanker(
            2, history_limit=66, width=16, layers=1, dropout=0.25, embedding_dim=8
        )
        self.model.eval()

    def test_padding_and_duplicates(self):
        short, repeated, empty, usable = feed(5), feed(), feed(0), feed(34)
        repeated["history_embeddings"][1] = repeated["history_embeddings"][0]
        decoy_hits_context = feed(34)
        decoy_hits_context["history_embeddings"][33] = decoy_hits_context[
            "history_embeddings"
        ][3]
        decoy_is_target = feed(34)
        decoy_is_target["history_embeddings"][33] = decoy_is_target[
            "history_embeddings"
        ][0]
        wrong_category = feed(34)
        wrong_category["history_category"][33] = 2
        zero_target = feed(34)
        zero_target["history_embeddings"][0].zero_()
        zero_pool = feed(34)
        zero_pool["history_embeddings"][33].zero_()
        all_bad = [
            short,
            repeated,
            empty,
            decoy_hits_context,
            decoy_is_target,
            wrong_category,
            zero_target,
            zero_pool,
        ]
        for batch in (collate_feeds(all_bad), collate_feeds([empty])):
            loss, count = history_aux_loss(self.model, batch)
            self.assertEqual((float(loss.detach()), count), (0.0, 0))
            loss.backward()
        loss_mixed, count = history_aux_loss(
            self.model, collate_feeds([usable, *all_bad])
        )
        loss_one, count_one = history_aux_loss(self.model, collate_feeds([usable]))
        self.assertEqual((count, count_one), (1, 1))
        torch.testing.assert_close(loss_mixed, loss_one)

    def test_future_features_do_not_affect_loss(self):
        row = feed()
        orig = collate_feeds([row])
        expected, _ = history_aux_loss(self.model, orig)
        changed = {k: v.clone() for k, v in orig.items()}
        for k in [
            "user_embedding",
            "candidate_category",
            "candidate_embeddings",
            "candidate_features",
        ]:
            changed[k].fill_(13)
        for k in ["history_type", "history_source"]:
            changed[k][:, 0] = 7
            changed[k][:, 33:] = 17
        changed["history_embeddings"][:, 65:] = 12
        changed["target"] = torch.zeros(1, 3)
        changed["position"] = torch.zeros(1, 3)
        val, count = history_aux_loss(self.model, changed)
        self.assertEqual(count, 1)
        torch.testing.assert_close(val, expected)

    def test_encoder_gradient_amp_and_rng_isolation(self):
        self.model.train()
        batch = collate_feeds([feed(), feed(0)])
        state = torch.get_rng_state().clone()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1000001)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss, count = history_aux_loss(self.model, batch)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual((count, loss.dtype), (1, torch.float32))
        loss.backward()
        for w in (
            self.model.encoder.layers[0].linear1.weight,
            self.model.item.weight,
            self.model.position.weight,
        ):
            self.assertTrue(torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0)
        self.assertIsNone(self.model.head[0].weight.grad)


def real_smoke():
    root = Path("/tmp/avito-ml-cup-2026/neural-raw/train")
    shard = sorted((root / "impressions").glob("*.parquet"))[0]
    data = FeedData(root, history_limit=256, limit=256, files=[shard])
    ck = torch.load(
        Path("solution/history-neural-fulltrain-r02/seed-666/pretrained.pt"),
        map_location="cpu",
        weights_only=False,
    )
    model = HistoryRanker(**ck["model_params"])
    model.load_state_dict(ck["state_dict"])
    model.train()
    results = []
    for start in range(0, len(data), 64):
        batch = collate_feeds(
            [data[i] for i in range(start, min(start + 64, len(data)))]
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(1000000 + start)
            loss, count = history_aux_loss(model, batch)
        model.zero_grad(set_to_none=True)
        loss.backward()
        grad = model.encoder.layers[0].linear1.weight.grad
        results.append(
            dict(
                feeds=len(batch["user_embedding"]),
                eligible=count,
                loss=float(loss.detach()),
                encoder_gradient_norm=float(grad.norm()),
            )
        )
        assert count > 0 and torch.isfinite(grad).all() and grad.norm() > 0
    return dict(
        cpu=True,
        step_taken=False,
        shard=shard.name,
        selection="first 256 chronological feeds",
        batches=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HistoryAuxTest)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.real_output:
        result = real_smoke()
        args.real_output.write_text(json.dumps(result, indent=2) + "\n")
        print(result)
