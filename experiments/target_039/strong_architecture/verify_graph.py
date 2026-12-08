"""Check actual graph construction and model scoring under candidate permutation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtri

from experiments.neural_fulltrain_20261117.compare import digest, per_feed_ndcg
from measure_graph import GraphReadout, data, neighbor_edges

HERE = Path(__file__).resolve().parent


def fixture():
    rng = np.random.default_rng(901)
    vectors = rng.standard_normal((17, 128), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    similarity = vectors @ vectors.T
    off_diag = similarity[~np.eye(len(vectors), dtype=bool)].reshape(len(vectors), -1)
    minimum_gap = np.diff(np.sort(off_diag, axis=1), axis=1).min()
    if minimum_gap <= 1e-6:
        raise ValueError("Fixture contains exact or effectively equal neighbor distances")
    category = rng.integers(1, 12, len(vectors), dtype=np.int64)
    anchor = ndtri((rng.permutation(len(vectors)) + 0.5) / len(vectors)).astype(np.float32)
    x = rng.standard_normal((len(vectors), 145), dtype=np.float32)
    torch.manual_seed(31)
    model = GraphReadout(x.shape[1]).eval()
    # Exercise both message passing and the final readout with nonzero weights.
    torch.nn.init.normal_(model.output[-1].weight, std=0.07)

    def predictions(order):
        index, edges = neighbor_edges(vectors[order], category[order], anchor[order])
        arguments = (
            x[order], category[order], anchor[order], index, edges,
            np.ones(index.shape, dtype=bool),
        )
        with torch.inference_mode():
            score = model(*(torch.from_numpy(arg)[None] for arg in arguments)).numpy()[0]
        return order[index], score

    reference, scores = predictions(np.arange(len(vectors)))
    maximum = 0.0
    for _ in range(32):
        order = rng.permutation(len(vectors))
        neighbors, logits = predictions(order)
        np.testing.assert_array_equal(neighbors, reference[order])
        np.testing.assert_allclose(logits, scores[order], rtol=0, atol=1e-6)
        np.testing.assert_array_equal(order[np.argsort(-logits)], np.argsort(-scores))
        maximum = max(maximum, float(np.abs(logits - scores[order]).max()))
    return {"permutations": 32, "candidates": len(vectors), "min_cosine_gap": float(minimum_gap),
            "neighbor_id_sets_and_order_exact": True, "rankings_exact": True, "max_abs_logit_delta": maximum}


def source_replay():
    recorded = json.loads((HERE / "graph-results.json").read_text())
    if digest(HERE / "protocol.json") != recorded["protocol_sha256"]:
        raise ValueError("Protocol digest differs from the run result")
    _, _, meta, observed = data()
    expected = recorded["coverage"]
    for field, value in observed.items():
        if field == "mean_cosine_by_graph":
            for graph, mean in value.items():
                np.testing.assert_allclose(mean, expected[field][graph], rtol=0, atol=2e-7)
        elif value != expected[field]:
            raise ValueError(f"Recorded key coverage or asset digest differs: {field}")
    row = ~meta["fit"][meta["row_group"]]
    feed, labels, rank = (meta[key][row] for key in ("feed", "y", "base"))
    who, scores = per_feed_ndcg(feed, labels, rank)
    np.testing.assert_array_equal(who, meta["ids"][~meta["fit"]])
    base = {}
    for wave in ("early", "late"):
        mask = meta[wave][~meta["fit"]]
        actual = float(scores[mask].mean())
        expected = recorded["evaluation"][wave]["means"]["r02"]["ndcg"]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
        base[wave] = actual
        result = recorded["evaluation"][wave]
        for pair, values in result["pairs"].items():
            candidate, reference = pair.split("_vs_")
            for metric, estimate in values.items():
                delta = result["means"][candidate][metric] - result["means"][reference][metric]
                np.testing.assert_allclose(estimate["delta_ndcg"], delta, rtol=0, atol=1e-15)
    return {"source_artifacts_and_coverage_match": True, "r02_actual_ndcg": base, "reported_deltas_match": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "verification.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = {"permutation": fixture(), "source_replay": source_replay()}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
