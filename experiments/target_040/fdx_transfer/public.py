"""Replace only the LambdaMART input in the archived two-stage public blend."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from evaluate import blend_rank_predictions, write_submission
from neural_prepare import write_json
from ..fdx_pilot.blend import CACHE, TEMPLATE
from ..full_graph.pool import KEYS, digest
from ..swing.measure import offsets
from ..swing.replacement import INCUMBENT, PUBLIC


EXPERIMENTS = Path(__file__).resolve().parents[1]
GRAPH = EXPERIMENTS / "full_graph"
PROMOTION = EXPERIMENTS / "promotion"
RUN = CACHE / "fdx-transfer-dec02"
ISSUED_TREE_RUN = CACHE / "tree-mixture-544-graph-student64-target-mix"
SCHEMA = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
STAGES = {"swa_and_tree": {"swa512": 0.25, "lambdamart": 0.75},
          "neural_and_stage1": {"neural": 0.5, "swa_and_tree": 0.5}}


def read_score(file, keys):
    frame = pl.read_parquet(file)
    if (frame.schema != SCHEMA or frame.height != keys.height
            or not frame["score"].is_finite().fill_null(False).all()):
        raise ValueError(f"Incorrect forecast table {file}")
    frame = frame.sort(KEYS)
    if not frame.select(KEYS).equals(keys):
        raise ValueError(f"Different official keys in {file}")
    return frame


def assigned(path, record, keys):
    receipt = json.loads(record.read_text())
    sha = digest(path)
    if (path.name != receipt["filename"] or not sha == receipt["local_sha256"] == receipt["downloaded_ods_sha256"]
            or receipt["status"] != "Success"):
        raise ValueError(f"Archived file differs from its scored receipt: {path}")
    return read_score(path, keys), {"file": str(path.resolve()), "sha256": sha,
                                    "public_ndcg": receipt["public_ndcg"], "receipt_sha256": digest(record)}


def exact_score(a, b):
    """Check all float32 score bits after both tables have been aligned to official keys."""
    np.testing.assert_array_equal(a.to_numpy().view(np.uint32), b.to_numpy().view(np.uint32))


class Replay:
    """Independent integer votes and the recorded descending item-ID tie order."""

    def __init__(self, keys):
        self.feed, self.item = (keys[name].to_numpy() for name in KEYS)
        self.starts, self.sizes = offsets(self.feed)
        self.rank_at_pos = np.arange(len(self.feed), dtype=np.int32) - np.repeat(self.starts, self.sizes) + 1
        self.maximum = np.repeat(self.sizes, self.sizes)
        if (len(self.feed), len(self.starts)) != (2_904_806, 28_595):
            raise ValueError("Incomplete official test keys")

    def ordinal(self, order):
        ranks = np.empty(len(self.feed), dtype=np.int32)
        ranks[order] = self.rank_at_pos
        return ranks

    def blend(self, a, b, vote_b):
        left = self.ordinal(np.lexsort((-self.item, a, self.feed)))
        right = self.ordinal(np.lexsort((-self.item, b, self.feed)))
        votes = left + vote_b * right
        return self.ordinal(np.lexsort((-self.item, b, votes, self.feed)))

    def changes(self, before, after):
        different = before != after
        old_top, new_top = before > self.maximum - 10, after > self.maximum - 10
        return {
            "first_changed": int(np.count_nonzero((after == self.maximum) & different)),
            "any_rank_changed": int(np.count_nonzero(np.maximum.reduceat(different, self.starts))),
            "candidate_ranks_changed": int(np.count_nonzero(different)),
            "top10_set_changed": int(np.count_nonzero(np.maximum.reduceat(old_top != new_top, self.starts))),
        }


def blend_stage(a, b, integer, vote_b):
    scores = blend_rank_predictions(a, b, vote_b / (1 + vote_b)).sort(KEYS)
    expected = integer.blend(a["score"].to_numpy(), b["score"].to_numpy(), vote_b)
    np.testing.assert_array_equal(scores["score"].to_numpy(), expected)
    return scores


def keyed_score_sha256(frame):
    """Hash sorted records as little-endian pairs of int32 keys and float32 scores."""
    records = np.empty(frame.height, dtype=[("feed_id", "<i4"), ("item_id", "<i4"), ("score", "<f4")])
    for key in records.dtype.names:
        records[key] = frame[key].to_numpy()
    return hashlib.sha256(records.tobytes()).hexdigest()


def tree_control(tree, candidate_receipt, issued_sha):
    """Prove that the tree was evaluated against the OOF forecast linked to the issued parent."""
    prior_val = ISSUED_TREE_RUN / "val.parquet"
    prior_test = ISSUED_TREE_RUN / "test.parquet"
    recipe_path, test_receipt_path = (ISSUED_TREE_RUN / name for name in ("recipe.json", "test.json"))
    recipe = json.loads(recipe_path.read_text())
    receipt = json.loads(test_receipt_path.read_text())
    prior_sha = digest(prior_val)
    if (digest(prior_test) != issued_sha or receipt["prediction_sha256"] != issued_sha
            or receipt["matching_val_sha"] != prior_sha or recipe["val_sha"] != prior_sha
            or receipt["model_sha256"] != recipe["model_sha"]):
        raise ValueError("The archived OOF run differs from the issued LambdaMART parent")
    candidate_val = tree / "tree-oof-val.parquet"
    candidate_val_sha = digest(candidate_val)
    if candidate_val_sha != candidate_receipt["val_sha256"]:
        raise ValueError("The extended tree's OOF forecast differs from its receipt")
    before = pl.read_parquet(prior_val).sort(KEYS)
    control = pl.read_parquet(candidate_val, columns=[*KEYS, "control"]).sort(KEYS)
    if (before.height != 1_389_971 or before.schema != SCHEMA
            or control.schema["control"] != pl.Float32 or not control.select(KEYS).equals(before.select(KEYS))):
        raise ValueError("Different OOF keys or score layout for the issued LambdaMART parent")
    exact_score(control["control"], before["score"])
    for wave in ("all", "early", "late"):
        np.testing.assert_allclose(candidate_receipt["waves"][wave]["ndcg"]["control"],
                                   recipe["waves"][wave]["ndcg"]["context"], atol=1e-10, rtol=0)
    return {"oof_control_rows": before.height, "oof_control_score_bits_verified": True,
            "oof_control_sha256": prior_sha, "candidate_oof_sha256": candidate_val_sha,
            "control_model_sha256": recipe["model_sha"], "control_test_sha256": issued_sha,
            "control_recipe_sha256": digest(recipe_path), "control_test_receipt_sha256": digest(test_receipt_path)}


def replacement_input(args, keys, template, integer, issued_sha):
    folder = args.run / args.candidate
    if args.candidate == "tree":
        candidate_path, raw_path, note_path = (folder / name for name in
                                              ("submission-tree.parquet", "tree-test-raw.parquet", "tree-oof.json"))
        raw_key = "raw_test_sha256"
    else:
        candidate_path, raw_path, note_path = (folder / name for name in
                                              ("submission.parquet", "test-raw.parquet", "test.json"))
        raw_key = "raw_sha256"
    note = json.loads(note_path.read_text())
    raw_sha, test_sha = digest(raw_path), digest(candidate_path)
    if (raw_sha != note[raw_key] or test_sha != note["submission_sha256"]
            or (note["test_rows"], note["test_feeds"]) != (keys.height, len(integer.sizes))):
        raise ValueError("Replacement forecast differs from its receipt")
    if args.candidate == "tree":
        control = tree_control(folder, note, issued_sha)
    else:
        if note["inputs"]["control_tree"]["sha256"] != issued_sha:
            raise ValueError("The replacement differs from the issued LambdaMART parent")
        control = {"control_test_sha256": issued_sha}
    replacement = read_score(candidate_path, keys)
    exact_score(replacement["score"], read_score(raw_path, keys)["score"])
    if not pl.read_parquet(candidate_path, columns=KEYS).equals(template):
        raise ValueError("The replacement submission order differs from the official sample")
    proof = {"kind": args.candidate, "file": str(candidate_path.resolve()), "sha256": test_sha,
             "raw_file": str(raw_path.resolve()), "raw_sha256": raw_sha, "receipt_sha256": digest(note_path),
             "matched_issued_control": control}
    return replacement, proof


def run(args):
    template = pl.read_parquet(args.template, columns=KEYS)
    keys = template.sort(KEYS)
    if len(keys) != 2_904_806 or keys.is_duplicated().any():
        raise ValueError("The official template must contain all unique pairs")
    integer = Replay(keys)
    records = {
        "swa512": (INCUMBENT, PUBLIC),
        "lambdamart": (GRAPH / "submission-lambdamart-testmix-graph512-student64.parquet",
                       GRAPH / "public-lambdamart-testmix-graph512-student64.json"),
        "neural": (GRAPH / "submission-mixture-graph512-student64.parquet",
                   GRAPH / "public-mixture-graph512-student64.json"),
        "swa_and_tree": (GRAPH / "submission-blend-lambdamart75-swa51225.parquet",
                         PROMOTION / "public-ods-rank-blend-75-25.json"),
        "champion": (GRAPH / "submission-blend-publicbest50-neural50.parquet",
                     PROMOTION / "public-ods-rank-blend-best50-neural50.json"),
    }
    sources, archived = {}, {}
    for name, (file, receipt) in records.items():
        sources[name], archived[name] = assigned(file, receipt, keys)
    stage1 = blend_stage(sources["swa512"], sources["lambdamart"], integer, 3)
    exact_score(stage1["score"], sources["swa_and_tree"]["score"])
    old = blend_stage(sources["neural"], stage1, integer, 1)
    exact_score(old["score"], sources["champion"]["score"])
    for role in ("swa_and_tree", "champion"):
        archived_keys = pl.read_parquet(records[role][0], columns=KEYS)
        if not archived_keys.equals(template):
            raise ValueError(f"Different sample order in archived {role}")
    print("Both archived stages reproduced on all", keys.height, "rows",
          "previous Public", archived["champion"]["public_ndcg"], flush=True)
    if args.old_only:
        return

    replacement, candidate_proof = replacement_input(args, keys, template, integer, archived["lambdamart"]["sha256"])
    next_stage1 = blend_stage(sources["swa512"], replacement, integer, 3)
    new = blend_stage(sources["neural"], next_stage1, integer, 1)
    changes = integer.changes(old["score"].to_numpy(), new["score"].to_numpy())
    if not changes["any_rank_changed"]:
        raise ValueError("The replacement changes no ranks in the final ensemble")
    output = args.run / ("public" if args.candidate == "tree" else "public-swap")
    output.mkdir(parents=True, exist_ok=True)
    final = output / "submission.parquet"
    with TemporaryDirectory(dir=output) as temp:
        pending = Path(temp) / final.name
        write_submission(new, args.template, pending)
        observed = pl.read_parquet(pending)
        if not observed.select(KEYS).equals(template):
            raise ValueError("Final submission order differs from the official sample")
        exact_score(read_score(pending, keys)["score"], new["score"])
        pending.replace(final)
    receipt = {
        "rows": keys.height, "feeds": len(integer.sizes), "stages": STAGES,
        "historical_sources": archived, "old_both_stages_score_bits_verified": True,
        "historical_stage1_raw_keyed_score_sha256": keyed_score_sha256(stage1),
        "historical_stage2_raw_keyed_score_sha256": keyed_score_sha256(old),
        "replacement": candidate_proof,
        "integer_rank_replay": True, "template_order_verified": True,
        "template_sha256": digest(args.template), "final_raw_keyed_score_sha256": keyed_score_sha256(new),
        "submission_file": str(final.resolve()), "submission_sha256": digest(final),
        "changes_vs_champion": changes,
        "previous_public_ndcg": archived["champion"]["public_ndcg"], "public_ndcg": None, "validation_ndcg": None,
        "evaluation": "Exploratory prediction with fixed weights. Candidate-level SWA512 validation scores are unavailable.",
    }
    write_json(output / "receipt.json", receipt)
    print(receipt["submission_file"], receipt["submission_sha256"], changes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--template", type=Path, default=TEMPLATE)
    parser.add_argument("--candidate", choices=("tree", "swap"), default="tree",
                        help="Replace the LambdaMART input with the feature tree or the graph swap")
    parser.add_argument("--old-only", action="store_true", help="Replay and check the archived artifacts without writing a candidate")
    run(parser.parse_args())
